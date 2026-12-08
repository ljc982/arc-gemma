# Changelog

## 0.1.0 — 2026-12-08

First public build.

- **Residency planner.** Reads GGUF metadata, computes hybrid SWA/full KV,
  estimates Vulkan scratch and refuses packs that would spill into shared
  memory.
- **Model-specific packs.** `speed` (8.0 GiB), `iq2`, `iq3`, `q3` and
  `balanced` profiles, with imatrix support for i-quants.
- **MTP.** Wires the 4-head `gemma4-assistant` drafter through llama.cpp
  `draft-mtp`; 61.7% draft acceptance, 127.6 tok/s on the speed pack.
- **Control plane.** Supervised engine process, OpenAI and Anthropic APIs,
  SSE streaming, request history.
- **Dashboard.** basalt/Strata-inspired live monitor: decode/prefill, MTP
  per-position acceptance, VRAM dedicated/shared, slots, request table and a
  30 × 128 expert residency map.
- **Benchmarks.** Reproducible scripts and raw results in `bench/results/`.

### Measured

- Baseline (source Q4_K_M, 14 CPU MoE layers): 19.8 tok/s decode,
  146 tok/s prefill.
- Speed pack (8.0 GiB, all resident): 93.8 tok/s decode, 1,859 tok/s prefill.
- Speed pack + MTP: 127.6 tok/s decode, 61.7% draft acceptance.
