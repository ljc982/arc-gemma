# Roadmap

## v0.1 — the residency release

- [x] GGUF reader, planner and hard spill guard
- [x] model-specific pack profiles
- [x] MTP drafter wiring through llama.cpp `draft-mtp`
- [x] OpenAI + Anthropic APIs, SSE streaming
- [x] basalt/Strata-style dashboard with live engine metrics
- [x] 30 × 128 expert residency map
- [x] benchmark and PPL harness
- [ ] publish IQ2/IQ3 pack results and choose the default
- [ ] screenshot and demo GIF

## v0.2 — adaptive MTP

Port basalt's `DraftPolicy` idea into the engine or the proxy:

- learn per-position acceptance;
- learn the round cost of each window size;
- choose the window with the best tokens/ms, with probes for unmeasured sizes;
- expose the chosen window per request in the dashboard.

Expected gain: 10–25% on prompts where the 4-draft window over-drafts.

## v0.3 — fused Vulkan MoE

Current decode runs `mul_mat_id` per expert.  A fused kernel would:

1. compute the router top-8;
2. gather the 8 expert gate/up matrices;
3. run gate/up in one workgroup set;
4. apply SwiGLU;
5. run down;
6. scatter-weight into the residual.

This is the Battlemage analogue of Strata's fused int8 DPAS expert kernel.  It
is the largest remaining kernel-level win for decode and prefill.

## v0.4 — INT8 DPAS prefill

Follow Strata's `INTEL_INT8_EXPERTS.md`: quantize activations to q8_1, decode
the quantized weights into the DPAS B operand, accumulate int32, and scale in
the epilogue.  On Battlemage the s8 DPAS 8×16×32 shape and large GRF are the
relevant primitives.  This targets prefill and long prompts.

## v0.5 — multi-slot

The current control plane runs one slot.  A multi-slot version needs:

- per-slot MTP state (the draft context already supports `n_seq`);
- KV pool accounting in the planner;
- slot-aware dashboard (the UI already renders a slot array).

## v1.0 — a native Arc engine

Only after the above are measured.  Candidates:

- Vulkan compute with `VK_KHR_cooperative_matrix` for prefill GEMMs;
- a SYCL/ESIMD backend for XMX, following Strata's Intel port;
- a custom `.arcpack` layout with interleaved gate/up and expert-major blocks.

The goal is to keep the residency guarantee and the dashboard while replacing
the generic ggml graph with a Gemma-4-only graph.
