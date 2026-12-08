#!/usr/bin/env python3
"""Build a calibration text for llama-imatrix from local documents.

No model is involved.  The output is a plain text file; it is ignored by git
because it is generated and may contain third-party snippets.  The project's
own docs are MIT and can be used freely.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

SUFFIXES = {".md", ".txt", ".py", ".cpp", ".h", ".hpp", ".js", ".html", ".css"}


def collect(root: Path, limit: int) -> list[Path]:
    out: list[Path] = []
    if not root.exists():
        return out
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in SUFFIXES:
            try:
                if p.stat().st_size < 2_000_000:
                    out.append(p)
            except OSError:
                pass
        if len(out) >= limit:
            break
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="calibration/calibration.txt")
    ap.add_argument("--max-files", type=int, default=180)
    ap.add_argument("roots", nargs="*", help="directories or files to concatenate")
    args = ap.parse_args()

    here = Path(__file__).resolve().parent.parent
    roots = [Path(r) for r in args.roots] or [
        here / "docs",
        here / "README.md",
        here / "arc",
        here / "web",
    ]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    files: list[Path] = []
    for r in roots:
        if r.is_file():
            files.append(r)
        else:
            files.extend(collect(r, args.max_files - len(files)))
        if len(files) >= args.max_files:
            break
    with out.open("w", encoding="utf-8", errors="replace") as fh:
        for p in files:
            try:
                text = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            fh.write(f"\n\n<!-- {p} -->\n\n")
            fh.write(text)
            total += len(text)
            if total > 2_000_000:
                break
    print(f"wrote {out} ({total/1e6:.2f} MB, {len(files)} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
