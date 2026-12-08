<p align="center">
  <img src="docs/assets/logo.svg" width="92" alt="arc-gemma logo">
</p>

<h1 align="center">arc-gemma</h1>

<p align="center">
  <b>Gemma 4 26B-A4B, fully resident on an Intel Arc B580.</b><br>
  94 tok/s decode · 1,859 tok/s prefill · 105 tok/s with 2-draft MTP.
</p>

<p align="center">
  <a href="LICENSE"><img alt="license" src="https://img.shields.io/badge/license-MIT-b6ff6a?style=flat-square"></a>
  <img alt="python" src="https://img.shields.io/badge/python-3.10%2B-5fe7ff?style=flat-square">
  <img alt="gpu" src="https://img.shields.io/badge/Intel%20Arc-B580-5fe7ff?style=flat-square">
  <img alt="model" src="https://img.shields.io/badge/Gemma%204-26B--A4B-b6ff6a?style=flat-square">
  <img alt="engine" src="https://img.shields.io/badge/engine-llama.cpp%20Vulkan-7f8f82?style=flat-square">
</p>

arc-gemma is a model-specific inference runtime and live X-ray dashboard for
`gemma4` 26B-A4B (30 layers, 128 experts, top-8) on a 12 GB Intel Arc.  It was
built after measuring what llama.cpp actually does on this model: the stock
Q4_K_M file is 16.8 GB, so the Vulkan allocator silently spills into shared
system memory and decode collapses to **19.8 tok/s**.

arc-gemma does not pretend the model fits.  It **repacks the model for the
card**, **proves residency before launch**, and uses the model's own **MTP
drafter** to verify several tokens per target forward.

```text
stock llama.cpp, 16.8 GB Q4_K_M, 14 MoE layers on CPU   19.8 tok/s
arc-gemma speed pack,  8.01 GiB, 100% dedicated VRAM    93.8 tok/s   (4.7x)
arc-gemma speed pack + 2-draft MTP                     104.7 tok/s   (5.3x)
```

> Model weights are **not** part of this repository.  `*.gguf`, `models/`,
> imatrix files and build logs are ignored.  You bring the source GGUF; the
> packer and planner do the rest.

---

## Why this exists

The B580 is a good Arc card for this model: 12 GB VRAM, ~456 GB/s, XMX and
`VK_KHR_cooperative_matrix`.  The problem is the file:

| Tensor family | Source Q4_K_M | Share |
| --- | ---: | ---: |
| routed experts (`ffn_*_exps`) | 15.1 GB | **90.2%** |
| embeddings / head | 0.83 GB | 5.0% |
| attention | 0.42 GB | 2.5% |
| shared FFN | 0.40 GB | 2.4% |

And the expert down-projections are not Q4 at all — they are a dynamic mix of
**Q8_0 and Q5_1** (3.86 GB + 2.86 GB).  That is why a "Q4_K_M" file is 16.8 GB.
On a 12 GB card, the driver backs the overflow with shared memory and every
token reads weights across PCIe.  The result is not a quantization tradeoff; it
is a memory-placement failure.

The measured residency cliff on this B580:

| Pack | Weights | pp512 | tg128 | Verdict |
| --- | ---: | ---: | ---: | --- |
| source Q4_K_M + 14 CPU MoE layers | 15.63 GiB | 146 t/s | 19.8 t/s | CPU-bound |
| Q3_K_M | 12.36 GiB | 109 t/s | 8.5 t/s | spills |
| Q2_K gate/up + Q4_0 down (Q6_K emb) | 10.18 GiB | 266 t/s | 13.8 t/s | spills |
| Q2_K gate/up + Q4_0 down (Q4_K emb) | 10.00 GiB | 270 t/s | 13.9 t/s | spills |
| Q3_K gate/up + Q2_0 down | 9.45 GiB | 254 t/s | 23.6 t/s | partially spills |
| Q2_K gate/up + Q4_0 down (8 of 30 layers) | 8.54 GiB | 756 t/s | 24.6 t/s | spills |
| tight: Q2_K + Q4_0 down (5 layers) + Q2_0 (25) | 8.34 GiB | 1,848 t/s | 93.9 t/s | resident only with a lean desktop |
| **speed: Q2_K gate/up + Q2_0 down** | **8.01 GiB** | **1,859 t/s** | **93.8 t/s** | **all resident** |
| speed + 2-draft MTP | 8.01 GiB | — | 104.7 t/s | 55.3% draft accept |

The lesson is blunt: on this card, **the last 0.3 GiB of weights can cost 75% of
decode throughput**.  arc-gemma plans for that before it starts.  The 8.01 GiB
speed pack is the robust default with the dashboard running; the 8.34 GiB
`tight` pack gains ~2 PPL but may spill when the desktop UI uses GPU.

Quality is the other axis.  Perplexity on [`docs/ppl.txt`](docs/ppl.txt)
(1,024 ctx, 2 chunks):

| Pack | PPL | Relative to source |
| --- | ---: | ---: |
| source Q4_K_M (14 CPU MoE layers) | 20.98 | 1.00x |
| quality: Q2_K gate/up + Q4_0 down, all 30 layers (10.0 GiB) | 19.46 | 0.93x |
| tight: Q4_0 down on 5 layers + Q2_0 on 25 (8.34 GiB) | 37.82 | 1.80x |
| **speed: Q2_0 down on all 30 layers (8.01 GiB)** | **39.55** | **1.89x** |

The speed pack is a 2.7 bpw expert pack.  It is coherent for chat and fast, but
it is **not** Q4_K_M quality.  The `quality` pack matches the source PPL but is
0.7 GiB over the resident budget and decodes at 13.9 t/s on this card.

## What is in the box

- **`arc pack`** — builds a dedicated-VRAM pack from the source GGUF, with
  model-specific profiles (expert gate/up, expert down, embedding, imatrix).
- **`arc serve`** — launches the Vulkan engine with a residency plan, MTP
  drafting, hybrid SWA/full KV in `q8_0`, and a spill guard that refuses to
  start a configuration that would silently fall into shared memory.
- **Dashboard** — a basalt/Strata-style monitor: decode and prefill speed,
  MTP per-position acceptance, live VRAM, slot state, request history, and a
  30 × 128 expert residency map.
- **OpenAI and Anthropic APIs** — `/v1/chat/completions`, `/v1/completions`,
  `/v1/messages`, with SSE streaming and the Gemma 4 chat template.
- **Benchmark tooling** — `arc bench`, `arc ppl`, and the raw results in
  `bench/results/`.

## Quick start (Windows + Arc B580)

Requirements: Windows 11, Intel Arc driver with Vulkan, a Vulkan build of
llama.cpp (`0.9.0` or a matching fork), Python 3.10+, and the source GGUF.

```powershell
git clone https://github.com/ljc982/arc-gemma
cd arc-gemma

# 1. Tell arc-gemma where llama.cpp and the source model live.
#    The repository never stores model weights.
python -m arc doctor --engine-dir "D:\path\to\llama.cpp" --models-dir "D:\path\to\models"

# 2. Build a pack.  The source is the 16.8 GB Q4_K_M GGUF.
python -m arc pack `
  --source "D:\download\Gemma4-26B-A4B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf" `
  --profile speed `
  --out "D:\path\to\models\gemma4-26b-a4b-arcspeed-lite.gguf" `
  --engine-dir "D:\path\to\llama.cpp"

# 3. Serve it with the MTP drafter and the dashboard.
python -m arc serve `
  --model "D:\path\to\models\gemma4-26b-a4b-arcspeed-lite.gguf" `
  --mtp "D:\path\to\models\mtp-gemma-4-26B-A4B-it.gguf" `
  --engine-dir "D:\path\to\llama.cpp" `
  --ctx 4096 --ubatch 256 --n-max 2 --port 8080 --open
```

The dashboard and API share `http://127.0.0.1:8080`.  The engine listens on
`127.0.0.1:8099` and is supervised by the control plane.

### If you do not have llama.cpp yet

```powershell
# Build the Vulkan engine once.  This is the same compute core the reference
# projects use; arc-gemma adds the model-specific pack, planner and control plane.
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
cmake -S . -B build-vulkan -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-vulkan --config Release -j
```

Point `--engine-dir` at the checkout.  `arc doctor` finds
`build-vulkan\bin\Release\llama-server.exe` automatically.

## The four pieces

### 1. Pack: make the weights fit, once

The default `speed` profile keeps attention, the shared FFN and the embedding at
Q4_K, and repacks only the routed experts:

| Tensor | Type | Why |
| --- | --- | --- |
| `ffn_gate_up_exps` (K=2816) | Q2_K | 128 experts, 8 used; most of the bytes |
| `ffn_down_exps` (K=704) | Q2_0 (Q4_0 on 5 layers in `tight`) | K=704 rules out K-quants (256-element blocks) |
| `token_embd` / head | Q4_K | tied output head, high leverage |
| attention / shared FFN | Q4_K | kept at the source precision; Q3_K here raised PPL to 42+ |

`quality` (10.0 GiB), `balanced`, `q3`, `iq3` and `iq2` profiles trade size
against quality.  IQ profiles require `--imatrix`; the repository includes the
calibration builder.  IQ2_XXS is fully resident at 9.0 GiB, but its Vulkan
dequant path is ~4x slower (24 t/s), so it is not the default.

### 2. Plan: never spill silently

`arc/plan.py` reads the GGUF metadata, computes the hybrid KV size (25
sliding-window layers of 1,024 plus 5 full-attention layers), estimates the
Vulkan scratch, and compares the total with the **free dedicated** budget minus
a 2.5 GiB reserve (desktop + driver + shaders; measured with the dashboard
open).  If it does not fit, `arc serve` refuses to start.  This one
check is the difference between 94 t/s and 14 t/s.

### 3. Decode: MTP verifies the window

The model ships a 4-head MTP drafter (`gemma4-assistant`, 252 MB).  The draft
context shares the target KV through `ctx_other`; each draft step is one small
forward.  The target then verifies the whole chain in a single batched forward
and accepts the longest matching prefix.  On the speed pack a 2-draft window
accepts **83 / 150 drafted tokens (55.3%)** and reaches 104.7 tok/s.  A 4-draft
window measured 89.7 tok/s on the same prompt (acceptance falls to ~35%), which
is why arc-gemma defaults to 2 drafts; the dashboard exposes per-position
acceptance so the window can be tuned per workload.

### 4. See it: the X-ray dashboard

The dashboard mirrors basalt's live monitor and Strata's tier monitor: speed,
drafts offered/accepted, per-position acceptance, prompt vs decode throughput,
VRAM dedicated vs shared, slots, and the 30 × 128 expert residency map.  Every
number is scraped from the engine (Prometheus `/metrics` and `/slots`), not
estimated in JavaScript.

![dashboard](docs/assets/dashboard.png)

The X-ray view shows all 3,840 routed experts (30 layers × 128) and the pack
composition; a spill-risk pack turns the map amber instead of green.

![x-ray](docs/assets/xray.png)

## API

OpenAI-compatible:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"gemma-4-26b-a4b","messages":[{"role":"user","content":"Hello"}],"stream":true}'
```

Anthropic-compatible:

```bash
curl http://127.0.0.1:8080/v1/messages \
  -H "Content-Type: application/json" \
  -d '{"model":"gemma-4-26b-a4b","max_tokens":256,"messages":[{"role":"user","content":"Hello"}]}'
```

Telemetry:

```bash
curl http://127.0.0.1:8080/api/status
curl http://127.0.0.1:8080/api/stats
curl http://127.0.0.1:8080/api/xray
curl http://127.0.0.1:8080/metrics
```

## Design notes: what we learned from basalt and Strata

This project stands on two excellent engines.  Neither is vendored; the ideas
are credited here and in [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md).

- **basalt** ([jesdga95/basalt](https://github.com/jesdga95/basalt), a Strata
  fork) documents the Gemma 4 architecture precisely: 25 sliding-window layers
  plus 5 full layers, per-head RMS norms, unscaled attention, softcapped head,
  and the `gemma4-assistant` drafter.  Its expert tier and draft-window
  controller (acceptance EMAs, cost model, probe logic) informed our MTP
  defaults and the dashboard's acceptance view.
- **Strata** ([Niko1221/Strata](https://github.com/Niko1221/Strata)) is the
  reference for running models that do not fit: expert slots, tier hit rate,
  routing prefetch, pinned RAM mirrors, and the Intel Arc SYCL path
  (`bmg-g21` = B580).  Its B580 measurements and "leave 1.5 GB free" advice
  match our spill cliff.  Its Battlemage int8/DPAS expert kernel is the model
  for our next kernel step.

arc-gemma is deliberately narrower than both: one architecture, one model, one
12 GB card.  That is what makes the pack and the planner possible.

## Roadmap

- Fused Vulkan MoE GEMV (`top-8` gather + gate/up + SwiGLU + down in one
  dispatch) to replace the per-expert `mul_mat_id` chain.
- Adaptive MTP window (basalt-style controller) instead of a fixed 4 drafts.
- INT8 DPAS prefill path for Battlemage, following Strata's fused int8 expert
  kernel design.
- Multi-slot continuous batching with the same residency guarantee.
- A `quality` profile with per-layer mixed expert precision.

## Repository layout

```text
arc-gemma/
├─ arc/            planner, GGUF reader, packer, engine supervisor, HTTP proxy
├─ web/            dashboard (vanilla HTML/CSS/JS, no build step)
├─ docs/           design, performance, packs, API, troubleshooting
├─ bench/results/  raw benchmark JSON
├─ scripts/        setup / run / bench helpers
├─ configs/        B580 profile
└─ calibration/    calibration builder (text is generated, not a model)
```

## License

MIT.  Model weights and the MTP drafter are not distributed here and remain
under their own licenses.  llama.cpp, basalt and Strata are credited in
[`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md).

## 中文摘要

arc-gemma 是专门为 **Gemma 4 26B-A4B + Intel Arc B580 (12GB)** 设计的推理程序。
原版 Q4_K_M 有 16.8GB，llama.cpp 在 B580 上会静默把权重溢出到共享内存，decode
只有 19.8 tok/s。本项目通过“针对该模型重新打包权重 + 启动前显存预算校验 + MTP
投机解码 + 可视化监控”把 decode 提升到 **104.7 tok/s**（2-draft MTP），prefill
提升到 **1,859 tok/s**。速度包为 8.01 GiB（PPL 39.5）；8.34 GiB 的 tight 包
PPL 37.8，但在桌面占用 GPU 时可能溢出。质量包 10.0 GiB 可达到源模型 PPL 19.5，
但会溢出 12GB 显存、decode 降到 13.9 tok/s。仓库不包含模型文件（`*.gguf` 已
忽略），需自行提供源模型与 MTP drafter。
