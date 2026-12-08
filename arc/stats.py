"""Live telemetry: llama-server Prometheus metrics, slots, GPU memory, history."""
from __future__ import annotations

import json
import os
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from typing import Any

_METRIC = re.compile(r"^(?P<name>[a-zA-Z0-9_:]+)(?:\{(?P<labels>[^}]*)\})?\s+(?P<value>[-+0-9.eE]+)\s*$")


def _get_json(url: str, timeout: float = 2.0) -> Any:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _get_text(url: str, timeout: float = 2.0) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read().decode("utf-8", "replace")


def parse_prometheus(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = _METRIC.match(line)
        if not m:
            continue
        key = m.group("name")
        labels = m.group("labels")
        if labels:
            key = f"{key}{{{labels}}}"
        try:
            out[key] = float(m.group("value"))
        except ValueError:
            pass
    return out


class GpuSampler:
    """Windows GPU Adapter Memory counters, sampled in the background.

    PDH through PowerShell is not free, so this runs at 2 s cadence and caches
    the last reading.  On non-Windows it is a no-op.
    """

    def __init__(self) -> None:
        self.dedicated_mib = 0.0
        self.shared_mib = 0.0
        self.ok = False
        self._stop = threading.Event()

    def start(self) -> None:
        if os.name != "nt":
            return
        threading.Thread(target=self._run, daemon=True).start()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        ps = (
            "$d=(Get-Counter '\\GPU Adapter Memory(*)\\Dedicated Usage').CounterSamples | "
            "Measure-Object CookedValue -Maximum; "
            "$s=(Get-Counter '\\GPU Adapter Memory(*)\\Shared Usage').CounterSamples | "
            "Measure-Object CookedValue -Maximum; "
            "Write-Output ('{0} {1}' -f [math]::Round($d.Maximum/1MB),[math]::Round($s.Maximum/1MB))"
        )
        while not self._stop.is_set():
            try:
                out = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps],
                                     capture_output=True, text=True, timeout=10,
                                     creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
                parts = out.stdout.strip().split()
                if len(parts) >= 2:
                    self.dedicated_mib = float(parts[-2])
                    self.shared_mib = float(parts[-1])
                    self.ok = True
            except Exception:
                pass
            self._stop.wait(2.0)


class StatsCollector:
    def __init__(self, base_url: str, plan: dict[str, Any], gpu_sampler: GpuSampler | None = None):
        self.base_url = base_url.rstrip("/")
        self.plan = plan
        self.gpu = gpu_sampler or GpuSampler()
        self.lock = threading.Lock()
        self.latest: dict[str, Any] = {
            "online": False,
            "decode_tps": 0.0,
            "prefill_tps": 0.0,
            "draft_accept": 0.0,
            "mean_accepted_len": 1.0,
            "draft_n": 0,
            "draft_accepted": 0,
            "verif_steps": 0,
            "per_pos": [],
            "prompt_tokens_total": 0,
            "predicted_tokens_total": 0,
            "requests_processing": 0,
            "requests_deferred": 0,
            "slots": [],
            "vram": {"dedicated_mib": 0, "shared_mib": 0},
        }
        self.history: deque[dict[str, Any]] = deque(maxlen=900)
        self.requests: deque[dict[str, Any]] = deque(maxlen=120)
        self.started = time.time()
        self._stop = threading.Event()
        self._prev: dict[str, float] | None = None
        self._prev_slots: dict[str, float] | None = None
        self._live_decode = 0.0
        self._live_prefill = 0.0

    def start(self) -> None:
        self.gpu.start()
        threading.Thread(target=self._run, daemon=True).start()

    def stop(self) -> None:
        self._stop.set()
        self.gpu.stop()

    def _run(self) -> None:
        while not self._stop.is_set():
            self.poll()
            self._stop.wait(0.75)

    def poll(self) -> None:
        try:
            metrics = parse_prometheus(_get_text(self.base_url + "/metrics"))
            slots = _get_json(self.base_url + "/slots")
        except Exception:
            with self.lock:
                self.latest["online"] = False
            return

        def g(name: str, default: float = 0.0) -> float:
            return float(metrics.get("llamacpp:" + name, default))

        draft = g("spec_decode_num_draft_tokens_total")
        accepted = g("spec_decode_num_accepted_tokens_total")
        steps = g("spec_decode_num_drafts_total")
        per_pos = []
        for i in range(8):
            key = f'llamacpp:spec_decode_num_accepted_tokens_per_pos_total{{position="{i}"}}'
            if key in metrics:
                per_pos.append(round(metrics[key] / steps, 3) if steps else 0.0)
        now = time.time()
        total_pred = g("tokens_predicted_total")
        total_prompt = g("prompt_tokens_total")
        busy = any(s.get("is_processing") for s in slots) if isinstance(slots, list) else False

        slot_list = []
        slot_decoded = 0
        slot_prompt = 0
        if isinstance(slots, list):
            for s in slots:
                nt = (s.get("next_token") or [{}])[0] if s.get("next_token") else {}
                decoded = int(nt.get("n_decoded") or 0)
                processed = int(s.get("n_prompt_tokens_processed") or 0)
                slot_decoded += decoded
                slot_prompt += processed
                slot_list.append({
                    "id": s.get("id"),
                    "n_ctx": s.get("n_ctx"),
                    "is_processing": s.get("is_processing"),
                    "n_prompt_tokens": s.get("n_prompt_tokens"),
                    "n_prompt_tokens_processed": processed,
                    "n_prompt_tokens_cache": s.get("n_prompt_tokens_cache"),
                    "n_decoded": decoded,
                    "n_remain": nt.get("n_remain"),
                    "speculative": s.get("speculative"),
                })

        live_d = 0.0
        live_p = 0.0
        if self._prev_slots and busy:
            dt = max(1e-3, now - self._prev_slots["t"])
            d_dec = slot_decoded - self._prev_slots["decoded"]
            d_pro = slot_prompt - self._prev_slots["prompt"]
            if d_dec > 0:
                live_d = d_dec / dt
            if d_pro > 0:
                live_p = d_pro / dt
        self._prev_slots = {"t": now, "decoded": slot_decoded, "prompt": slot_prompt}
        self._prev = {"t": now, "pred": total_pred, "prompt": total_prompt}
        # Slot progress is live; the Prometheus counters are flushed at the end
        # of a request.  Prefer slot deltas, then fall back to counter deltas.
        if live_d > 0:
            self._live_decode = live_d
        elif busy:
            self._live_decode *= 0.55
        else:
            self._live_decode = 0.0
        if live_p > 0:
            self._live_prefill = live_p
        elif busy:
            self._live_prefill *= 0.55
        else:
            self._live_prefill = 0.0
        decode_tps = self._live_decode if busy else g("predicted_tokens_seconds")
        prefill_tps = self._live_prefill if busy else g("prompt_tokens_seconds")
        engine_mib = round(
            float(self.plan.get("model_mib", 0)) + float(self.plan.get("kv_mib", 0)) +
            float(self.plan.get("scratch_mib", 0)) + float(self.plan.get("mtp_mib", 0)), 0
        )
        sample = {
            "online": True,
            "t": now,
            "decode_tps": round(decode_tps, 2),
            "prefill_tps": round(prefill_tps, 2),
            "draft_n": int(draft),
            "draft_accepted": int(accepted),
            "verif_steps": int(steps),
            "draft_accept": round(accepted / draft, 3) if draft else 0.0,
            "mean_accepted_len": round(1.0 + accepted / steps, 2) if steps else 1.0,
            "per_pos": per_pos,
            "prompt_tokens_total": int(g("prompt_tokens_total")),
            "predicted_tokens_total": int(g("tokens_predicted_total")),
            "requests_processing": int(g("requests_processing")),
            "requests_deferred": int(g("requests_deferred")),
            "n_tokens_max": int(g("n_tokens_max")),
            "slots": slot_list,
            "vram": {
                "engine_mib": engine_mib,
                "dedicated_mib": round(self.gpu.dedicated_mib, 0),
                "adapter_dedicated_mib": round(self.gpu.dedicated_mib, 0),
                "shared_mib": round(self.gpu.shared_mib, 0),
                "budget_mib": self.plan.get("budget_mib", 0),
                "free_gib": self.plan.get("gpu", {}).get("free_mib", 0) / 1024,
            },
        }
        with self.lock:
            self.latest = sample
            self.history.append({
                "t": sample["t"],
                "decode_tps": sample["decode_tps"],
                "prefill_tps": sample["prefill_tps"],
                "draft_accept": sample["draft_accept"],
                "dedicated_mib": sample["vram"]["dedicated_mib"],
                "shared_mib": sample["vram"]["shared_mib"],
            })

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            data = json.loads(json.dumps(self.latest))
            data["history"] = list(self.history)[-240:]
            data["requests"] = list(self.requests)[-30:]
            data["uptime_s"] = round(time.time() - self.started, 1)
            return data

    def record_request(self, rec: dict[str, Any]) -> None:
        with self.lock:
            self.requests.append(rec)
