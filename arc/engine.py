"""Supervised llama-server engine process with the arc-gemma launch policy."""
from __future__ import annotations

import json
import os
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .plan import EngineBinaries, Gpu, find_engine, make_plan, plan_flags


@dataclass
class EngineConfig:
    model: Path
    mtp: Path | None
    gpu: Gpu
    host: str = "127.0.0.1"
    port: int = 8099
    ctx: int = 8192
    ubatch: int = 512
    kv_type: str = "q8_0"
    n_max: int = 2
    parallel: int = 1
    threads: int = 6
    engine_dir: Path | None = None
    extra_args: list[str] = field(default_factory=list)
    metrics: bool = True
    force: bool = False


def _port_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) != 0


class EngineProcess:
    def __init__(self, cfg: EngineConfig):
        self.cfg = cfg
        self.engine: EngineBinaries = find_engine(cfg.engine_dir)
        if not self.engine.server:
            raise RuntimeError("llama-server not found; set ARC_LLAMA_DIR or --engine-dir")
        self.plan = make_plan(cfg.model, cfg.gpu, cfg.ctx, cfg.ubatch, cfg.kv_type,
                              mtp_mib=320.0 if cfg.mtp else 0.0)
        self.command = self._command()
        self.proc: subprocess.Popen | None = None
        self.log_path = Path.cwd() / "logs" / f"engine-{cfg.port}.log"
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_tail: deque[str] = deque(maxlen=200)
        self.started_at: float | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()

    def _command(self) -> list[str]:
        cfg = self.cfg
        assert self.engine.server
        cmd = [str(self.engine.server), "-m", str(cfg.model)]
        cmd += plan_flags(self.plan, cfg.mtp, cfg.n_max, cfg.parallel)
        # plan_flags emits a fixed --host 127.0.0.1
        cmd[cmd.index("--host") + 1] = cfg.host
        cmd += ["--port", str(cfg.port), "-t", str(cfg.threads), "--no-webui", "--log-colors", "off"]
        if not cfg.metrics:
            cmd = [c for i, c in enumerate(cmd) if not (c == "--metrics")]
        cmd += cfg.extra_args
        return cmd

    def start(self, timeout: float = 240.0) -> None:
        if not _port_free(self.cfg.host, self.cfg.port):
            raise RuntimeError(f"port {self.cfg.port} is already in use")
        if not self.plan["fits"] and not self.cfg.force:
            raise RuntimeError(
                f"pack does not fit dedicated VRAM: {self.plan['verdict']} "
                f"(model {self.plan['model_mib']:.0f} + kv {self.plan['kv_mib']:.0f} + "
                f"scratch {self.plan['scratch_mib']:.0f} MiB > budget {self.plan['budget_mib']:.0f} MiB). "
                f"Use a smaller profile, ctx, or ubatch."
            )
        log = open(self.log_path, "w", encoding="utf-8", errors="replace")
        creation = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        self.proc = subprocess.Popen(
            self.command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            creationflags=creation, cwd=str(self.engine.root or Path.cwd()),
        )
        self.started_at = time.time()
        threading.Thread(target=self._reader, args=(log,), daemon=True).start()
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"engine exited with {self.proc.returncode}:\n" + "\n".join(self.log_tail))
            try:
                with urllib.request.urlopen(f"http://{self.cfg.host}:{self.cfg.port}/health", timeout=2) as r:
                    data = json.loads(r.read().decode("utf-8"))
                    if data.get("status") == "ok":
                        return
            except Exception:
                pass
            time.sleep(1.0)
        self.stop()
        raise RuntimeError("engine did not become healthy in time:\n" + "\n".join(self.log_tail))

    def _reader(self, log) -> None:
        assert self.proc and self.proc.stdout is not None
        for line in self.proc.stdout:
            line = line.rstrip()
            self.log_tail.append(line)
            log.write(line + "\n")
            log.flush()

    def stop(self, timeout: float = 10.0) -> None:
        self._stop.set()
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout)
        self.proc = None

    @property
    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    @property
    def pid(self) -> int | None:
        return self.proc.pid if self.proc else None

    def status(self) -> dict[str, Any]:
        return {
            "alive": self.alive,
            "pid": self.pid,
            "uptime_s": round(time.time() - self.started_at, 1) if self.started_at else 0,
            "command": self.command,
            "plan": self.plan,
            "log": str(self.log_path),
            "log_tail": list(self.log_tail)[-30:],
        }
