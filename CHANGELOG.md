# Changelog

## 0.1.0 — 2026-12-08

First public build.

- **Residency planner.** Reads GGUF metadata, computes hybrid SWA/full KV,
  estimates Vulkan scratch and the MTP drafter, and refuses packs that would
  spill into shared memory. 2.5 GiB desktop/driver reserve, calibrated with the
  dashboard open on the B580.
- **Model-specific packs.** `speed` (8.01 GiB, 93.8 tok/s), `tight` (8.34 GiB,
  PPL 37.8, may spill), `quality` (10.0 GiB, source-level PPL but spills),
  `q3`, `iq2`, `iq3` and `reference`, with imatrix support for i-quants.
- **MTP.** Wires the 4-head `gemma4-assistant` drafter through llama.cpp
  `draft-mtp`. Default 2-draft window: 55.3% acceptance, 104.7 tok/s.
- **Control plane.** Supervised engine process, OpenAI and Anthropic APIs,
  SSE streaming, request history.
- **Dashboard.** basalt/Strata-inspired live monitor: decode/prefill, MTP
  per-position acceptance, VRAM dedicated/shared, slots, request table and a
  30 × 128 expert residency map.
- **Benchmarks.** Reproducible scripts and raw results in `bench/results/`.

### Measured

- Baseline (source Q4_K_M, 14 CPU MoE layers): 19.8 tok/s decode,
  146 tok/s prefill.
- Speed pack (8.01 GiB, all resident): 93.8 tok/s decode, 1,859 tok/s prefill,
  PPL 39.5.
- Speed pack + 2-draft MTP: 104.7 tok/s, 55.3% acceptance.
- Tight pack (8.34 GiB): 93.9 tok/s, PPL 37.8, may spill with the dashboard.
- Quality pack (10.0 GiB): PPL 19.5 but spills; 13.9 tok/s.

### Notes from the quality frontier

- Q2_0 expert-down costs ~1.8x PPL regardless of gate/up precision.
- Q4_0 expert-down on all 30 layers matches the source (PPL 19.5) but is
  0.7 GiB over the resident budget.
- Q3_K attention/embedding is not a viable way to save the last 0.3 GiB; PPL
  rises to 42+.
- IQ2_XXS is resident at 9.0 GiB but its Vulkan dequant path is ~4x slower.
- The MTP drafter can be quantized to Q2_K (152 MB vs 252 MB) to buy headroom;
  the target verifies every emitted token.
