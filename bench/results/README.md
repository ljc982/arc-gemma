# Benchmark results

Each JSON file is a raw run from `llama-bench` (via `python -m arc bench`) or
`llama-perplexity`.  Keep the following with every result:

- pack path and size,
- profile (expert gate/up, expert down, embedding types),
- GPU and driver,
- `ctx`, `ubatch`, KV type,
- whether the pack stayed in dedicated VRAM (dedicated/shared MiB),
- the exact command.

`summary.json` is the hand-curated headline table used by `README.md` and
`docs/PERFORMANCE.md`; the per-run files are the evidence.

Do not commit a speed claim measured while the pack spilled.  The B580's
dedicated budget is the variable that dominates this model.
