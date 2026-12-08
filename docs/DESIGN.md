# Design

## 1. Target and envelope

| | |
| --- | --- |
| GPU | Intel Arc B580, Battlemage `bmg-g21`, 12,190 MiB reported, ~11,421 MiB free |
| Driver / API | Intel 32.0.101.9175, Vulkan 1.4, `VK_KHR_cooperative_matrix`, int8 dot |
| Host | Ryzen 5 5600 (6C/12T, AVX2), 16 GiB DDR4, NVMe |
| Model | `gemma4` 26B-A4B, Q4_K_M dynamic, 16.8 GB source |
| MTP | `gemma4-assistant`, 4 layers, 252 MB |
| Engine | llama.cpp 0.9.0 Vulkan build (`build-vulkan`) |

The B580 has enough raw bandwidth for this model (456 GB/s; ~2.2 GB of active
weights per token at 4.5 bpw gives a ~200 tok/s memory ceiling), but not enough
**dedicated** VRAM for the source file.  On Windows/WDDM the driver can back a
Vulkan allocation with shared system memory.  The application sees a successful
allocation; the GPU sees PCIe.  That is the failure this project is built
around.

## 2. Model anatomy (read from the GGUF, not guessed)

```
architecture         gemma4
layers               30   (25 sliding-window, 5 full)
hidden               2816
attention heads      16   / KV heads 8 (SWA) or 2 (full)
head dim             256 (SWA) / 512 (full)
experts              128, top-8
expert FFN           704
shared FFN           2112
context              262,144
rope                 base 1e6, SWA base 1e4
sliding window       1024
vocab                262,144 (tied embedding/head)
```

Tensor byte budget of the source pack:

| Family | Bytes | Share |
| --- | ---: | ---: |
| experts | 15.13 GB | 90.2% |
| embedding/head | 0.83 GB | 5.0% |
| attention | 0.42 GB | 2.5% |
| shared FFN | 0.40 GB | 2.4% |
| norms | 0.002 GB | 0.0% |

The experts are the whole game.  A quick type histogram explains why the file
is so large:

| Type | Bytes | bpw | Where |
| --- | ---: | ---: | --- |
| Q4_K | 9.35 GB | 4.50 | expert gate/up, attention, shared |
| Q8_0 | 3.86 GB | 8.50 | many expert down projections |
| Q5_1 | 2.86 GB | 5.50 | other expert down projections |
| Q6_K | 0.67 GB | 6.56 | token embedding, some V |

`ffn_down_exps.weight` has shape `[704, 2816, 128]`.  Its reduction dimension is
**704**, which is not divisible by the 256-element block of K-quants.  That is
why the down projection falls back to Q8_0/Q5_1 in the source and why our
packer uses block-32 formats (`Q4_0`, `Q2_0`) there.

## 3. The residency cliff

All numbers are `llama-bench`, Vulkan, `-ngl 99 -fa 1 -ub 256`,
`q8_0` K/V, 6 threads.

| Pack | Size | pp512 | tg128 | What happened |
| --- | ---: | ---: | ---: | --- |
| source + 14 CPU MoE layers | 15.63 GiB | 146.28 | 19.84 | 14 layers computed on CPU |
| Q3_K_M | 12.36 GiB | 108.68 | 8.54 | driver spill |
| Q2_K/Q4_0, Q6_K emb | 10.18 GiB | 265.51 | 13.79 | driver spill (~2 GiB shared) |
| Q2_K/Q4_0, Q4_K emb | 10.00 GiB | 269.67 | 13.87 | driver spill |
| Q3_K/Q2_0, Q4_K emb | 9.45 GiB | 254.00 | 23.60 | partial spill |
| Q2_K/Q4_0 8 layers, Q2_0 22 | 8.54 GiB | 755.81 | 24.64 | spills |
| tight: Q2_K + Q4_0 5 layers + Q2_0 25 | 8.34 GiB | 1,848.19 | 93.87 | resident only with a lean desktop |
| **speed: Q2_K/Q2_0, Q4_K emb** | **8.01 GiB** | **1,859.43** | **93.83** | **all resident** |

A GPU memory sample of the 10.18 GiB pack showed **9,830 MiB dedicated +
2,017 MiB shared**.  The Vulkan allocator had crossed the dedicated budget.
Reducing the pack to 8.01 GiB removed the shared spill and multiplied decode by
**4.7x**.  Prefill improved by **12.7x**.

The practical budget on this machine is `free_mib - 2.5 GiB`; weights, KV,
scratch and the MTP drafter must fit below it.  `arc plan` enforces exactly that.
The 2.5 GiB is calibrated with the dashboard/desktop active: 8.01 GiB stays
resident, 8.34 GiB is conditional, 8.54 GiB spills.

Quality on `docs/ppl.txt` (1,024 ctx, 2 chunks): source 20.98, all-Q4_0-down
quality pack 19.46, 10-layer mix 29.85, tight (5-layer mix) 37.82, speed 39.55.
The speed pack is fast but not Q4 quality.

## 4. What we took from basalt

basalt (`jesdga95/basalt`) is a Strata fork aimed at Blackwell.  Its Gemma 4
page is the best public description of this architecture, and its spec
controller is the best public description of how to price a draft window.

Concrete lessons:

1. **Layer split.** 25 SWA + 5 full.  This makes the KV cache small: a 32K
   context needs only ~0.75 GiB in FP16 (or ~0.38 GiB in FP8), not the 4 GiB a
   naive all-full-attention calculation gives.
2. **The drafter is part of the model.**  `gemma4-assistant` reads the target's
   last normed hidden state and the anchor token, has 4 layers, and predicts
   up to 4 drafts.  llama.cpp's `draft-mtp` path already implements the
   `ctx_other` / shared-KV mechanics.
3. **Draft windows are a cost problem.**  basalt's `DraftPolicy` learns
   per-position acceptance and round cost, then chooses the window with the best
   tokens/ms, with probes so a stale cost cannot veto a size forever.  Our
   default is a fixed 4; the dashboard exposes the per-position acceptance the
   adaptive controller needs, and the roadmap item is to port the controller.
4. **Group-by-expert.**  In prefill, many tokens route to the same expert;
   grouping rows per expert and running one larger GEMM is much faster than
   128 small ones.  This is the next kernel step.
5. **The monitor is a product.**  basalt shows where expert lookups were served
   (VRAM/peer/CPU/RAM) and every request's speed.  Our X-ray view is the same
   idea for a single-tier, all-resident pack.

## 5. What we took from Strata

Strata (`Niko1221/Strata`) is the reference for "the model does not fit" and for
Intel Arc.

Concrete lessons:

1. **Expert slots and tiers.**  Strata treats experts as a cache: VRAM slots,
   pinned RAM mirror, file tier.  It reports `hit_rate`, `pcie_share`,
   `ram_blobs`, `file_blobs`, and prefetches from the router.  Our pack avoids
   the tier entirely, but the planner and X-ray are designed to report a tier if
   one is introduced.
2. **Do not over-allocate on Arc.**  The Intel page is explicit: "Do not ask for
   more VRAM than the card has. On the `xe` driver an allocation past VRAM can
   push buffers into RAM until the machine runs out of memory and stalls. Leave
   about 1.5 GB free."  Our 2.5 GiB reserve (measured desktop + driver +
   shader overhead with the dashboard open) and hard refusal come directly
   from this.
3. **The Arc port is SYCL, not CUDA.**  Strata's Battlemage path uses ESIMD and
   the s8 DPAS 8x16x32 combination; its fused int8 expert kernel decodes
   quantized weights directly into the DPAS B operand.  That is the design we
   will follow for a native Arc prefill kernel.
4. **Hybrid attention needs a ring.**  SWA layers keep a fixed ring of 1,024
   cells; full layers grow.  llama.cpp already implements this for Gemma 4; our
   KV estimate follows it.
5. **Measure the tiers, not the vibes.**  Strata's `--stats` prints expert
   reads, read time, and prefetch hits per request.  Our dashboard scrapes the
   engine's Prometheus counters and labels every number with its source.

## 6. arc-gemma architecture

```
┌──────────────────────────────┐       ┌───────────────────────────────┐
│ arc control plane (Python)   │       │ llama.cpp Vulkan engine       │
│  · GGUF reader / planner     │ HTTP  │  · gemma4 graph               │
│  · pack profiles             │──────▶│  · hybrid SWA/full KV (q8_0)  │
│  · engine supervisor         │       │  · MTP draft-mtp (ctx_other)  │
│  · dashboard + API proxy     │◀──────│  · /metrics /slots /health    │
└──────────────────────────────┘  SSE  └───────────────────────────────┘
             │
             ▼
   browser: decode/prefill, MTP acceptance,
   VRAM, slots, 30×128 expert map, chat
```

### Pack layer

`arc/pack.py` chooses tensor types from a profile and calls `llama-quantize`
with options **before** the positional arguments (a real footgun: options after
the model path are silently ignored).  Profiles:

| Profile | gate/up | down | embedding | ~size | notes |
| --- | --- | --- | --- | ---: | --- |
| `speed` | Q2_K | Q2_0 | Q4_K | 8.01 GiB | default; 93.8 / 104.7 MTP |
| `tight` | Q2_K | Q4_0 on 5 layers, Q2_0 on 25 | Q4_K | 8.34 GiB | PPL 37.8; may spill |
| `iq2` | IQ2_XXS | Q4_0 | Q4_K | 9.0 GiB | resident but slow IQ kernel |
| `iq3` | IQ3_XXS | Q2_0 | Q4_K | 8.9 GiB | needs imatrix; slow IQ kernel |
| `q3` | Q3_K | Q2_0 | Q4_K | 9.45 GiB | near the cliff; spills |
| `balanced` | Q2_K | Q4_0 | Q4_K | 10.0 GiB | PPL 19.5 but spills; quality reference |
| `reference` | source | source | source | 15.63 GiB | baseline only |

### Planner

`arc/plan.py` reads the metadata and estimates:

```
weights = file size
kv      = Σ_layers  cells(layer) × kv_heads(layer) × (k_dim + v_dim) × bytes
cells   = min(ctx, 1024) for SWA layers, ctx for full layers
scratch = 96 MiB + 0.22 × ubatch + 0.01 × ctx
budget  = free_mib - 1536
fits    = weights + kv + scratch <= budget
```

The planner is deliberately conservative.  The cost of a false positive is an
80% decode regression; the cost of a false negative is using a smaller pack than
necessary.

### Engine

The compute core is llama.cpp's Vulkan backend.  This is a deliberate v1
decision: the graph, Gemma 4 attention, MTP chain, KV cache and samplers are
already correct and validated, and rewriting them would not be the first
bottleneck.  The first bottleneck was placement.  The control plane adds:

- a hard residency check before launch;
- a model-specific flag set (`-ngl 99 -ncmoe 0`, `-fa on`, `q8_0` K/V,
  `-ub 256`–`512`, `draft-mtp`);
- supervision, health checks and log capture;
- a proxy that records engine timings per request;
- live telemetry.

### MTP

The drafter is loaded as a separate 252 MB model with
`LLAMA_CONTEXT_TYPE_MTP` and `ctx_other = target`.  The target extracts
`h_nextn`; the MTP layers consume it as an embedding state; the target verifies
the chain in one batch.  Measured on the speed pack:

```
draft_n          150     (2-draft window)
draft_n_accepted  83    (55.3%)
predicted        104.7 tok/s   (vs 93.8 without drafting)
```

A 4-draft window accepted 93/263 (35.4%) and reached only 89.7 tok/s on the same
prompt.  The acceptance is lower than basalt's 0.86 prior, so a fixed 4 is not
optimal.  The dashboard shows per-position rates; the next step is the adaptive
window.

### Dashboard

The web app polls `/api/status`, `/api/stats` and `/api/xray` once per second.
`/api/stats` is a parsed view of the engine's Prometheus counters plus `/slots`
and Windows GPU adapter memory.  No speed number is computed from wall-clock
guesswork when the engine can report it.

## 7. Limitations and non-goals

- **One model.** The planner, pack profiles and chat template assume `gemma4`
  26B-A4B.  Other models are rejected by `arc verify`.
- **One card.** No layer split, no peer GPU, no CPU expert tier.  The pack is
  designed to make the tier unnecessary on 12 GB.
- **Quality is quantized.** The speed pack is a 2.6 bpw expert pack.  It is fast
  and coherent for chat, but it is not Q4_K_M quality.  Use `iq2`/`iq3` when
  quality matters and measure with `arc ppl`.
- **The engine is llama.cpp today.** The roadmap is a fused Vulkan MoE kernel
  and an adaptive MTP controller; both are additive, not a rewrite.
- **Vision is not included.** This GGUF is text-only.  The planner ignores
  vision projectors.

## 8. Why not write a full Vulkan engine from scratch?

Because the measured bottleneck is not a missing kernel yet.

- The 16.8 GB pack spends most of its time in PCIe/shared-memory reads.  No
  shader fixes that; placement does.
- Once resident, the 8.01 GiB pack already reaches 1,859 tok/s prefill and
  93.8 tok/s decode with the stock Vulkan kernels.
- The next measured inefficiency is the per-expert MoE dispatch and the MTP
  window.  Those are targeted, testable changes.

A full engine would be justified after the fused MoE kernel and adaptive MTP
have been measured; at that point the remaining gaps will be known.
