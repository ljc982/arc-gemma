"""arc-gemma command line."""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from .engine import EngineConfig, EngineProcess
from .gguf import read_gguf, summarize
from .pack import build_command, estimate_size_gib, pack as build_pack, verify_pack
from .plan import (PROFILES, detect_gpu, find_engine, find_models, make_plan,
                   system_ram_gib)


def _default_model(models: dict[str, Any]) -> Path:
    p = models.get("model")
    if not p:
        raise SystemExit("no Gemma 4 pack found; pass --model or put a .gguf in models/")
    return Path(p)


def cmd_doctor(args) -> int:
    engine = find_engine(args.engine_dir)
    gpu = detect_gpu(engine)
    models = find_models(args.models_dir)
    info = {
        "engine": engine.as_dict(),
        "engine_ok": engine.ok,
        "gpu": gpu.__dict__,
        "ram_gib": system_ram_gib(),
        "models": {k: (str(v) if isinstance(v, Path) else [str(x) for x in v] if isinstance(v, list) else v)
                   for k, v in models.items()},
        "profiles": {k: {"label": v["label"], "estimate_gib": estimate_size_gib(k),
                         "description": v["description"]} for k, v in PROFILES.items()},
    }
    plans = {}
    for p in models.get("packs", [])[:12]:
        try:
            plans[p.name] = make_plan(p, gpu, ctx=args.ctx, ubatch=args.ubatch, kv_type=args.kv)
        except Exception as e:
            plans[p.name] = {"error": str(e)}
    info["plans"] = plans
    if args.json:
        print(json.dumps(info, indent=2, default=str))
        return 0
    print("arc-gemma doctor")
    print(f"  engine      : {'OK' if engine.ok else 'MISSING'} {engine.root or ''}")
    print(f"    server    : {engine.server}")
    print(f"    quantize  : {engine.quantize}")
    print(f"  GPU         : {gpu.name}  {gpu.total_mib} MiB total / {gpu.free_mib} MiB free")
    print(f"  system RAM  : {system_ram_gib()} GiB")
    print(f"  model       : {models.get('model')}")
    print(f"  MTP drafter : {models.get('mtp')}")
    print("  packs:")
    for name, p in plans.items():
        if "error" in p:
            print(f"    {name}: ERROR {p['error']}")
            continue
        flag = "OK" if p["fits"] else p["verdict"].upper()
        print(f"    {name:42s} {p['model']['size_gib']:6.2f} GiB  {flag:8s} "
              f"headroom {p['headroom_gib']:6.2f} GiB")
    return 0


def cmd_serve(args) -> int:
    engine = find_engine(args.engine_dir)
    gpu = detect_gpu(engine)
    models = find_models(args.models_dir)
    model = Path(args.model) if args.model else _default_model(models)
    mtp = Path(args.mtp) if args.mtp else (Path(models["mtp"]) if models.get("mtp") else None)
    if mtp and not mtp.is_file():
        print(f"warning: MTP drafter not found: {mtp}", file=sys.stderr)
        mtp = None

    if args.attach:
        from urllib.parse import urlparse
        u = urlparse(args.attach)
        upstream_host, upstream_port = u.hostname or "127.0.0.1", u.port or 8099
        proc = None
        plan = make_plan(model, gpu, args.ctx, args.ubatch, args.kv,
                         mtp_mib=320.0 if mtp else 0.0)
    else:
        if not engine.ok:
            raise SystemExit("llama-server not found; pass --engine-dir")
        ctx, ub = args.ctx, args.ubatch
        if not args.no_autotune:
            candidates = [(ctx, ub), (ctx, 256), (ctx, 128),
                          (min(ctx, 4096), 256), (min(ctx, 4096), 128),
                          (min(ctx, 2048), 128), (min(ctx, 2048), 64)]
            seen = set()
            for c, u in candidates:
                if (c, u) in seen:
                    continue
                seen.add((c, u))
                p = make_plan(model, gpu, c, u, args.kv, mtp_mib=320.0 if mtp else 0.0)
                if p["fits"]:
                    if (c, u) != (args.ctx, args.ubatch):
                        print(f"  autotune: ctx {args.ctx}->{c}, ubatch {args.ubatch}->{u} to stay resident")
                    ctx, ub = c, u
                    break
        cfg = EngineConfig(
            model=model, mtp=mtp, gpu=gpu, host="127.0.0.1", port=args.engine_port,
            ctx=ctx, ubatch=ub, kv_type=args.kv, n_max=args.n_max,
            parallel=args.parallel, threads=args.threads, engine_dir=args.engine_dir,
            extra_args=args.extra or [], force=args.force,
        )
        proc = EngineProcess(cfg)
        plan = proc.plan
        print("arc-gemma · plan")
        print(json.dumps({k: proc.plan[k] for k in ("verdict", "fits", "model_mib", "kv_mib",
                                                    "scratch_mib", "mtp_mib", "budget_mib",
                                                    "headroom_gib")}, indent=2))
        print("  command: " + " ".join(proc.command))
        if not proc.plan["fits"] and not args.force:
            raise SystemExit("pack does not fit dedicated VRAM; use a smaller profile/ctx/ubatch or --force")
        print("  loading ...")
        proc.start(timeout=args.timeout)
        print(f"  engine ready (pid {proc.pid})")
        upstream_host, upstream_port = "127.0.0.1", args.engine_port

    info = summarize(read_gguf(model))
    from .server import ArcServer
    app = ArcServer(proc, upstream_host, upstream_port, gpu, info,
                    str(mtp) if mtp else None, args.host, args.port, args.open, plan=plan)
    try:
        app.serve()
    except KeyboardInterrupt:
        print("\nstopping ...")
    return 0


def cmd_pack(args) -> int:
    models = find_models(args.models_dir)
    source = Path(args.source) if args.source else None
    if not source:
        # prefer the untransformed reference, then any gemma pack
        cands = [p for p in models.get("all", []) if "gemma" in p.name.lower() and "mtp" not in p.name.lower()]
        ref = [p for p in cands if "16B" in p.name or "26B" in p.name or "Q4_K_M" in p.name]
        source = (ref or cands or [None])[0]
    if not source:
        raise SystemExit("no source GGUF; pass --source")
    res = build_pack(source, args.profile, args.out, args.engine_dir, args.threads,
                     args.imatrix, args.dry_run, args.force)
    if not args.dry_run:
        engine = find_engine(args.engine_dir)
        gpu = detect_gpu(engine)
        out = Path(res["output"])
        plan = make_plan(out, gpu, ctx=args.ctx, ubatch=args.ubatch, kv_type=args.kv)
        print(f"  plan: {plan['verdict']}  model {plan['model_mib']:.0f} MiB + "
              f"kv {plan['kv_mib']:.0f} + scratch {plan['scratch_mib']:.0f} "
              f"<= budget {plan['budget_mib']:.0f} MiB  (headroom {plan['headroom_gib']:.2f} GiB)")
    return 0


def cmd_verify(args) -> int:
    res = verify_pack(args.model)
    print(json.dumps(res, indent=2))
    return 0 if res["ok"] else 1


def cmd_packs(args) -> int:
    models = find_models(args.models_dir)
    engine = find_engine(args.engine_dir)
    gpu = detect_gpu(engine)
    for p in models.get("packs", []):
        try:
            plan = make_plan(p, gpu, ctx=args.ctx, ubatch=args.ubatch, kv_type=args.kv)
            print(f"{p.name:48s} {plan['model']['size_gib']:6.2f} GiB  {plan['verdict']:8s} "
                  f"headroom {plan['headroom_gib']:6.2f} GiB")
        except Exception as e:
            print(f"{p.name:48s} ERROR {e}")
    return 0


def cmd_bench(args) -> int:
    engine = find_engine(args.engine_dir)
    if not engine.bench:
        raise SystemExit("llama-bench not found")
    model = Path(args.model) if args.model else _default_model(find_models(args.models_dir))
    out = Path(args.out or (Path("bench/results") / f"{model.stem}-{int(time.time())}.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(engine.bench), "-m", str(model), "-ngl", "99", "-ncmoe", str(args.ncmoe),
           "-p", str(args.pp), "-n", str(args.tg), "-r", str(args.reps), "-fa", "1",
           "-ub", str(args.ubatch), "-t", str(args.threads), "-ctk", args.kv, "-ctv", args.kv,
           "-o", "json"]
    print(" ".join(cmd))
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    if res.returncode != 0:
        print(res.stderr[-4000:])
        return res.returncode
    try:
        data = json.loads(res.stdout)
    except Exception:
        data = {"raw": res.stdout}
    payload = {"model": str(model), "gpu": detect_gpu(engine).__dict__,
               "pp": args.pp, "tg": args.tg, "ctx": args.ctx, "ubatch": args.ubatch,
               "kv": args.kv, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
               "results": data}
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(res.stdout[-4000:])
    print(f"saved {out}")
    return 0


def cmd_ppl(args) -> int:
    engine = find_engine(args.engine_dir)
    if not engine.perplexity:
        raise SystemExit("llama-perplexity not found")
    model = Path(args.model)
    cmd = [str(engine.perplexity), "-m", str(model), "-f", str(args.text),
           "-c", str(args.ctx), "-b", "512", "-ub", "256", "-ngl", "99", "-ncmoe", str(args.ncmoe),
           "-fa", "1", "-ctk", args.kv, "-ctv", args.kv, "-t", str(args.threads)]
    if args.chunks:
        cmd += ["--chunks", str(args.chunks)]
    print(" ".join(cmd))
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)
    text = res.stdout + res.stderr
    m = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)", text)
    print(text[-3000:])
    if m:
        print(f"PPL={m.group(1)}")
        if args.out:
            Path(args.out).write_text(json.dumps({"model": str(model), "ppl": float(m.group(1)),
                                                  "ctx": args.ctx, "chunks": args.chunks}, indent=2))
    return 0 if res.returncode == 0 else res.returncode


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="arc-gemma", description="Gemma 4 26B-A4B on Intel Arc")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, models=True, engine=True):
        if engine:
            p.add_argument("--engine-dir", help="llama.cpp checkout or build dir")
        if models:
            p.add_argument("--models-dir", help="directory containing the GGUF packs")
        p.add_argument("--ctx", type=int, default=8192)
        p.add_argument("--ubatch", type=int, default=512)
        p.add_argument("--kv", default="q8_0", choices=["q8_0", "q4_0", "f16"])
        p.add_argument("--threads", type=int, default=6)

    p = sub.add_parser("doctor", help="show GPU, engine, packs and residency plans")
    common(p)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("serve", help="launch the engine and dashboard")
    common(p)
    p.add_argument("--model")
    p.add_argument("--mtp")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--engine-port", type=int, default=8099)
    p.add_argument("--n-max", type=int, default=4)
    p.add_argument("--parallel", type=int, default=1)
    p.add_argument("--attach", help="attach to an existing llama-server instead of launching")
    p.add_argument("--open", action="store_true", help="open the dashboard in the browser")
    p.add_argument("--force", action="store_true", help="start even if the planner predicts a spill")
    p.add_argument("--no-autotune", action="store_true", help="keep the requested ctx/ubatch")
    p.add_argument("--timeout", type=float, default=300)
    p.add_argument("--extra", nargs=argparse.REMAINDER, help="extra llama-server flags")
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("pack", help="build a VRAM-resident pack from the source GGUF")
    p.add_argument("--source")
    p.add_argument("--profile", default="balanced", choices=list(PROFILES))
    p.add_argument("--out")
    p.add_argument("--engine-dir")
    p.add_argument("--models-dir")
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--imatrix")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--ctx", type=int, default=8192)
    p.add_argument("--ubatch", type=int, default=512)
    p.add_argument("--kv", default="q8_0")
    p.set_defaults(func=cmd_pack)

    p = sub.add_parser("verify", help="inspect a pack")
    p.add_argument("--model", required=True)
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("packs", help="list packs with residency plans")
    common(p)
    p.set_defaults(func=cmd_packs)

    p = sub.add_parser("bench", help="run llama-bench and save a result")
    common(p)
    p.add_argument("--model")
    p.add_argument("--pp", type=int, default=512)
    p.add_argument("--tg", type=int, default=128)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--ncmoe", type=int, default=0, help="CPU MoE layers (only for the source/reference pack)")
    p.add_argument("--out")
    p.set_defaults(func=cmd_bench)

    p = sub.add_parser("ppl", help="measure perplexity on a text file")
    common(p)
    p.add_argument("--model", required=True)
    p.add_argument("--text", required=True)
    p.add_argument("--chunks", type=int, default=4)
    p.add_argument("--ncmoe", type=int, default=0, help="CPU MoE layers (only for the source/reference pack)")
    p.add_argument("--out")
    p.set_defaults(func=cmd_ppl)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
