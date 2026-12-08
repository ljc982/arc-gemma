"""Hardware detection and the B580 VRAM budget planner.

The central lesson from the baseline: llama.cpp will happily allocate past the
Arc's dedicated budget and silently back the overflow with shared system memory.
Decode then falls from ~94 t/s to ~14 t/s.  arc-gemma refuses that failure mode:
the planner computes weights + KV + scratch before launch and marks a pack
"resident" only when it fits with headroom.
"""
from __future__ import annotations

import ctypes
import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

from .gguf import GGUFInfo, estimate_kv_bytes, read_gguf

MIB = 1024 * 1024
GIB = 1024 * 1024 * 1024
RESERVE_MIB = 1536  # driver + desktop + command buffers, per Strata's Arc advice

PROFILES: dict[str, dict[str, Any]] = {
    "speed": {
        "label": "Speed · 8.0 GiB",
        "description": "Q2_K expert gate/up + Q2_0 expert down + Q4_K embedding. Fits with ~3 GiB headroom; lowest quality.",
        "tensor_types": [
            ("ffn_gate_up_exps", "q2_K"),
            ("ffn_down_exps", "q2_0"),
        ],
        "token_embedding_type": "q4_K",
        "expect_gib": 8.0,
        "quality": 2,
    },
    "balanced": {
        "label": "Balanced · 9.5 GiB",
        "description": "Q2_K expert gate/up + Q4_0 expert down + Q4_K embedding. Near the resident limit; best down-projection quality that still fits.",
        "tensor_types": [
            ("ffn_gate_up_exps", "q2_K"),
            ("ffn_down_exps", "q4_0"),
        ],
        "token_embedding_type": "q4_K",
        "expect_gib": 9.5,
        "quality": 3,
    },
    "q3": {
        "label": "Q3 experts · 9.45 GiB",
        "description": "Q3_K expert gate/up + Q2_0 expert down + Q4_K embedding. Partially spills on a 12 GB B580.",
        "tensor_types": [
            ("ffn_gate_up_exps", "q3_K"),
            ("ffn_down_exps", "q2_0"),
        ],
        "token_embedding_type": "q4_K",
        "expect_gib": 9.45,
        "quality": 3,
    },
    "iq2": {
        "label": "IQ2 experts · 8.7 GiB",
        "description": "IQ2_XXS expert gate/up + Q4_0 expert down + Q4_K embedding. Needs an imatrix; keeps down projection quality.",
        "tensor_types": [
            ("ffn_gate_up_exps", "iq2_xxs"),
            ("ffn_down_exps", "q4_0"),
        ],
        "token_embedding_type": "q4_K",
        "expect_gib": 8.74,
        "quality": 3,
    },
    "iq3": {
        "label": "IQ3 experts · 8.7 GiB",
        "description": "IQ3_XXS expert gate/up + Q2_0 expert down + Q4_K embedding. Needs an imatrix; better gate/up, weaker down.",
        "tensor_types": [
            ("ffn_gate_up_exps", "iq3_xxs"),
            ("ffn_down_exps", "q2_0"),
        ],
        "token_embedding_type": "q4_K",
        "expect_gib": 8.74,
        "quality": 3,
    },
    "reference": {
        "label": "Reference Q4_K_M · 15.6 GiB",
        "description": "Unmodified source pack. Does not fit 12 GB; requires CPU expert offload and is 5-7x slower.",
        "tensor_types": [],
        "token_embedding_type": None,
        "expect_gib": 15.6,
        "quality": 5,
    },
}


@dataclass
class Gpu:
    name: str
    total_mib: int = 0
    free_mib: int = 0
    backend: str = "vulkan"
    driver: str = ""
    raw: str = ""

    @property
    def total_gib(self) -> float:
        return round(self.total_mib / 1024, 1)

    @property
    def free_gib(self) -> float:
        return round(self.free_mib / 1024, 1)


@dataclass
class EngineBinaries:
    root: Path | None
    server: Path | None
    bench: Path | None
    quantize: Path | None
    perplexity: Path | None
    cli: Path | None

    @property
    def ok(self) -> bool:
        return self.server is not None

    def as_dict(self) -> dict[str, str | None]:
        return {k: (str(v) if v else None) for k, v in asdict(self).items() if k != "root"}


def _exe(name: str) -> str:
    return name + (".exe" if os.name == "nt" else "")


def find_engine(explicit: str | Path | None = None) -> EngineBinaries:
    roots: list[Path] = []
    if explicit:
        p = Path(explicit)
        roots.append(p if p.is_dir() else p.parent)
    for env in ("ARC_LLAMA_DIR", "LLAMA_CPP_DIR"):
        if os.environ.get(env):
            roots.append(Path(os.environ[env]))
    here = Path(__file__).resolve()
    for parent in here.parents:
        roots.append(parent)
        roots.extend(sorted(parent.glob("llama.cpp*")))
    which = shutil.which(_exe("llama-server"))
    if which:
        roots.append(Path(which).parent)

    for root in roots:
        if not root or not root.exists():
            continue
        for sub in ("build-vulkan/bin/Release", "build-vulkan/bin", "build/bin/Release",
                    "build/bin", "bin", "build/Release", ""):
            d = root / sub if sub else root
            server = d / _exe("llama-server")
            if server.is_file():
                return EngineBinaries(
                    root=root,
                    server=server,
                    bench=_first(d / _exe("llama-bench")),
                    quantize=_first(d / _exe("llama-quantize")),
                    perplexity=_first(d / _exe("llama-perplexity")),
                    cli=_first(d / _exe("llama-cli")),
                )
    return EngineBinaries(None, None, None, None, None, None)


def _first(p: Path) -> Path | None:
    return p if p.is_file() else None


def detect_gpu(engine: EngineBinaries | None = None) -> Gpu:
    if engine and engine.bench:
        try:
            p = subprocess.run([str(engine.bench), "--list-devices"], capture_output=True,
                               text=True, timeout=30)
            out = p.stdout + p.stderr
        except Exception:
            out = ""
        m = re.search(r"(Vulkan\d+):\s*(.+?)\s*\((\d+)\s*MiB,\s*(\d+)\s*MiB free\)", out)
        if m:
            return Gpu(name=m.group(2).strip(), total_mib=int(m.group(3)),
                       free_mib=int(m.group(4)), raw=m.group(0))
    try:
        out = subprocess.run(["vulkaninfo", "--summary"], capture_output=True, text=True, timeout=30).stdout
        name = re.search(r"deviceName\s*=\s*(.+)", out)
        if name:
            return Gpu(name=name.group(1).strip(), raw="vulkaninfo")
    except Exception:
        pass
    return Gpu(name="Unknown GPU")


def system_ram_gib() -> float:
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]
    m = MEMORYSTATUSEX()
    m.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return round(m.ullTotalPhys / GIB, 1)


def find_models(base: str | Path | None = None) -> dict[str, Path | None]:
    bases: list[Path] = []
    if base:
        bases.append(Path(base))
    for env in ("ARC_MODELS_DIR",):
        if os.environ.get(env):
            bases.append(Path(os.environ[env]))
    here = Path(__file__).resolve().parent.parent
    bases.extend([here / "models", here.parent / "models"])
    ggufs: list[Path] = []
    for b in bases:
        if b and b.is_dir():
            ggufs.extend(b.glob("*.gguf"))
    # de-dupe, newest first
    seen: set[Path] = set()
    uniq: list[Path] = []
    for p in sorted(ggufs, key=lambda p: p.stat().st_mtime, reverse=True):
        if p not in seen:
            seen.add(p)
            uniq.append(p)
    mtp = next((p for p in uniq if "mtp" in p.name.lower() and "gemma" in p.name.lower()), None)
    packs = [p for p in uniq if p != mtp and "gemma" in p.name.lower()]
    # Prefer a pack that is designed to be fully resident.  `balanced` is kept
    # as a warning profile, not as the default.
    for needle in ("arciq3", "arciq2", "arcspeed-lite", "arcspeed"):
        hit = next((p for p in packs if needle in p.name.lower()), None)
        if hit:
            preferred = hit
            break
    else:
        preferred = next((p for p in packs if "arc" in p.name.lower()), None) or (packs[0] if packs else None)
    return {
        "model": preferred,
        "mtp": mtp,
        "packs": packs,
        "all": uniq,
    }


def kv_mib(info: GGUFInfo, ctx: int, kv_bpw: float = 8.5) -> float:
    return estimate_kv_bytes(info, ctx, kv_bpw) / MIB


def estimate_scratch_mib(ubatch: int, ctx: int) -> float:
    # A conservative Vulkan graph/scratch estimate.  Decode is small; the big
    # term is the prefill ubatch.  Measured on the B580: ~180 MiB at ub=512.
    return 96.0 + 0.22 * max(128, ubatch) + 0.01 * ctx


def make_plan(model_path: str | Path, gpu: Gpu, ctx: int = 8192,
              ubatch: int = 512, kv_type: str = "q8_0",
              reserve_mib: int = RESERVE_MIB, mtp_mib: float = 0.0) -> dict[str, Any]:
    info = read_gguf(model_path)
    model_mib = info.size_bytes / MIB
    kv_type_bpw = {"f16": 17.0, "q8_0": 8.5, "q4_0": 4.5}.get(kv_type, 8.5)
    kv = kv_mib(info, ctx, kv_type_bpw)
    scratch = estimate_scratch_mib(ubatch, ctx)
    total = model_mib + kv + scratch + mtp_mib
    free = gpu.free_mib or max(0, gpu.total_mib - 2048)
    budget = free - reserve_mib
    fits = total <= budget
    headroom = budget - total
    if fits:
        verdict = "resident"
    elif total <= free - 512:
        verdict = "tight"
    else:
        verdict = "spill"
    return {
        "gpu": asdict(gpu),
        "model": {
            "name": info.name,
            "path": str(info.path),
            "size_gib": round(model_mib / 1024, 2),
            "arch": info.arch,
            "layers": info.block_count,
            "experts": info.get("expert_count"),
            "experts_used": info.get("expert_used_count"),
            "context_max": info.get("context_length"),
        },
        "ctx": ctx,
        "ubatch": ubatch,
        "kv_type": kv_type,
        "model_mib": round(model_mib, 1),
        "kv_mib": round(kv, 1),
        "scratch_mib": round(scratch, 1),
        "mtp_mib": round(mtp_mib, 1),
        "reserve_mib": reserve_mib,
        "budget_mib": round(budget, 1),
        "headroom_mib": round(headroom, 1),
        "headroom_gib": round(headroom / 1024, 2),
        "verdict": verdict,
        "fits": fits,
        "spill_risk": verdict != "resident",
    }


def plan_flags(plan: dict[str, Any], mtp: str | Path | None, n_max: int = 4,
               parallel: int = 1) -> list[str]:
    flags = [
        "--host", "127.0.0.1",
        "-c", str(plan["ctx"]),
        "-b", str(max(512, plan["ubatch"] * 2)),
        "-ub", str(plan["ubatch"]),
        "-ngl", "99",
        "-ncmoe", "0",
        "-fa", "on",
        "-ctk", plan["kv_type"],
        "-ctv", plan["kv_type"],
        "-np", str(parallel),
        "--metrics",
    ]
    if mtp:
        flags += [
            "-md", str(mtp),
            "-ngld", "99",
            "--spec-type", "draft-mtp",
            "--spec-draft-n-max", str(n_max),
        ]
    return flags


def write_manifest(pack: str | Path, profile: str, extra: dict[str, Any] | None = None) -> Path:
    pack = Path(pack)
    info = read_gguf(pack)
    manifest = {
        "pack": str(pack),
        "profile": profile,
        "summary": {
            "name": info.name,
            "arch": info.arch,
            "size_gib": round(info.size_bytes / GIB, 3),
            "layers": info.block_count,
            "experts": info.get("expert_count"),
            "experts_used": info.get("expert_used_count"),
            "types": {k: round(v / GIB, 3) for k, v in info.type_histogram().items()},
            "categories": {k: round(v / GIB, 3) for k, v in info.category_bytes().items()},
        },
    }
    if extra:
        manifest.update(extra)
    out = pack.with_suffix(pack.suffix + ".arc.json")
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out
