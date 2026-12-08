# Contributing

arc-gemma is intentionally narrow: Gemma 4 26B-A4B on a 12 GB Intel Arc.  Please
keep changes inside that scope.

## Good first issues

- Add a per-layer mixed expert profile (e.g. Q4_0 down on the first N layers).
- Port basalt's draft-window controller to the proxy or engine.
- Add a `--json` output to `arc doctor`.
- Improve the dashboard's request table (prompt preview, cancel button).
- Add a Linux path for GPU memory sampling (sysfs `mem_info_vram_used`).

## Development

```powershell
python -m arc doctor
python -m unittest discover -s tests
```

No third-party Python packages are required.  The web app is vanilla
HTML/CSS/JS and must stay build-free.

## Benchmark changes

Any performance change must come with:

- the exact pack (profile and size),
- the raw `llama-bench` JSON in `bench/results/`,
- a before/after table,
- a residency note (dedicated vs shared MiB).

Do not submit a speed claim measured while the pack spills.

## Code style

- Python: standard library, type hints where useful, no global state.
- Web: no frameworks, no CDN, accessible labels.
- Docs: explain the measurement, not just the result.
