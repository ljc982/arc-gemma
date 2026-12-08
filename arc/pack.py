"""Model-specific pack builder.

arc-gemma does not try to run every GGUF.  It targets exactly
`gemma4` 26B-A4B (30 layers, 128 experts, top-8) and converts the source pack
into a layout that fits the Arc B580's *dedicated* VRAM budget.

The important discovery behind these profiles: the source Q4_K_M file is
16.8 GB because its expert down-projections are Q8_0/Q5_1.  Expert gate/up are
only Q4_K.  Repacking experts is therefore the highest-leverage change: it turns
a 14 t/s spill-bound load into a fully resident 94+ t/s load.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from .gguf import TENSOR_TYPES, read_gguf
from .plan import PROFILES, find_engine, write_manifest

# Rough parameter counts for the 26B-A4B expert tensors, used only for dry-run
# estimates before the real quantizer prints its exact size.
N_LAYERS = 30
EXPERT_GATE_UP_PARAMS = 30 * 507_510_400
EXPERT_DOWN_PARAMS = 30 * 253_755_392
NON_EXPERT_GIB = 1.18  # Q4_K attention/shared + Q4_K token embedding + norms


def _type_bpw(name: str) -> float:
    from .gguf import TYPE_BPW
    if name in TYPE_BPW:
        return TYPE_BPW[name]
    upper = name.upper()
    for k, v in TYPE_BPW.items():
        if k.upper() == upper:
            return v
    return 4.5


def estimate_size_gib(profile: str, token_bpw: float | None = None) -> float:
    p = PROFILES[profile]
    if p.get("expect_gib"):
        return float(p["expect_gib"])
    if not p["tensor_types"]:
        return 15.6
    types = dict(p["tensor_types"])
    gu = _type_bpw(types.get("ffn_gate_up_exps", "q4_K"))
    dn = _type_bpw(types.get("ffn_down_exps", "q4_K"))
    emb = token_bpw if token_bpw is not None else _type_bpw(p.get("token_embedding_type") or "q4_K")
    # token embedding is ~738M params
    emb_gib = 738_197_248 * emb / 8 / 2**30
    experts_gib = (EXPERT_GATE_UP_PARAMS * gu + EXPERT_DOWN_PARAMS * dn) / 8 / 2**30
    return round(experts_gib + NON_EXPERT_GIB - 0.39 + emb_gib, 2)


def build_command(engine_quantize: Path, source: Path, output: Path, profile: str,
                  threads: int = 6, imatrix: Path | None = None,
                  base_type: str = "Q4_K_M") -> list[str]:
    p = PROFILES[profile]
    cmd = [str(engine_quantize), "--allow-requantize"]
    if imatrix:
        cmd += ["--imatrix", str(imatrix)]
    for tensor, qtype in p["tensor_types"]:
        cmd += ["--tensor-type", f"{tensor}={qtype}"]
    if p.get("token_embedding_type"):
        cmd += ["--token-embedding-type", p["token_embedding_type"]]
    cmd += [str(source), str(output), base_type, str(threads)]
    return cmd


def pack(source: str | Path, profile: str, out: str | Path | None = None,
         engine_dir: str | Path | None = None, threads: int = 6,
         imatrix: str | Path | None = None, dry_run: bool = False,
         force: bool = False) -> dict[str, Any]:
    if profile not in PROFILES:
        raise SystemExit(f"unknown profile {profile!r}; choose from {', '.join(PROFILES)}")
    source = Path(source)
    if not source.is_file():
        raise SystemExit(f"source pack not found: {source}")
    engine = find_engine(engine_dir)
    if not engine.quantize:
        raise SystemExit("llama-quantize not found; pass --engine-dir or set ARC_LLAMA_DIR")
    if profile == "reference":
        raise SystemExit("the 'reference' profile is the untouched source pack; nothing to build")
    if profile in ("iq2", "iq3") and not imatrix:
        raise SystemExit(f"profile {profile!r} uses i-quants and requires --imatrix "
                         "(build one with llama-imatrix; see docs/PACKS.md)")
    out = Path(out) if out else source.with_name(f"{source.stem}-{profile}.gguf")
    if out.exists() and not force:
        raise SystemExit(f"output exists: {out} (use --force to overwrite)")

    est = estimate_size_gib(profile)
    cmd = build_command(engine.quantize, source, out, profile, threads, imatrix)

    print(f"arc-gemma · pack {profile}")
    print(f"  source : {source}  ({source.stat().st_size / 2**30:.2f} GiB)")
    print(f"  output : {out}")
    print(f"  estimate: ~{est:.2f} GiB")
    print("  command : " + " ".join(f'"{c}"' if " " in c else c for c in cmd))
    if dry_run:
        return {"dry_run": True, "command": cmd, "estimate_gib": est, "profile": profile}

    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log_path = out.with_suffix(".quantize.log")
    with open(log_path, "w", encoding="utf-8", errors="replace") as log:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, errors="replace", bufsize=1)
        assert proc.stdout is not None
        last = 0.0
        for line in proc.stdout:
            log.write(line)
            if time.time() - last > 2:
                print("  " + line.rstrip()[:160])
                last = time.time()
        rc = proc.wait()
    if rc != 0 or not out.exists():
        raise SystemExit(f"quantize failed (exit {rc}); see {log_path}")

    info = read_gguf(out)
    if info.arch != "gemma4":
        raise SystemExit(f"unexpected architecture {info.arch!r} in output")
    manifest = write_manifest(out, profile, {
        "source": str(source),
        "imatrix": str(imatrix) if imatrix else None,
        "quantize_seconds": round(time.time() - t0, 1),
        "estimate_gib": est,
        "actual_gib": round(out.stat().st_size / 2**30, 3),
        "types": {k: round(v / 2**30, 3) for k, v in info.type_histogram().items()},
        "profile_description": PROFILES[profile]["description"],
    })
    print(f"  done: {out.stat().st_size / 2**30:.2f} GiB in {time.time() - t0:.0f}s")
    print(f"  manifest: {manifest}")
    return {"output": str(out), "manifest": str(manifest),
            "size_gib": round(out.stat().st_size / 2**30, 3), "profile": profile}


def verify_pack(path: str | Path) -> dict[str, Any]:
    info = read_gguf(path)
    problems: list[str] = []
    if info.arch != "gemma4":
        problems.append(f"architecture is {info.arch}, expected gemma4")
    names = {t.name for t in info.tensors}
    for required in ("token_embd.weight", "blk.0.ffn_gate_up_exps.weight", "blk.0.ffn_down_exps.weight"):
        if required not in names:
            problems.append(f"missing tensor {required}")
    hist = info.type_histogram()
    expert_types: dict[str, int] = {}
    for t in info.tensors:
        if "_exps" in t.name:
            expert_types[t.type_name] = expert_types.get(t.type_name, 0) + 1
    return {
        "ok": not problems,
        "problems": problems,
        "path": str(path),
        "size_gib": round(info.size_bytes / 2**30, 3),
        "arch": info.arch,
        "layers": info.block_count,
        "experts": info.get("expert_count"),
        "types_gib": {k: round(v / 2**30, 3) for k, v in hist.items()},
        "expert_tensor_types": expert_types,
    }
