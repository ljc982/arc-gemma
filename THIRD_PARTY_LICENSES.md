# Third-party notices

arc-gemma is an independent project.  It uses ideas and measurements from the
following open-source projects and does not vendor their source code.

## llama.cpp

- Repository: <https://github.com/ggml-org/llama.cpp>
- License: MIT
- Use: the Vulkan compute engine, `llama-server`, `llama-quantize`,
  `llama-imatrix`, `llama-bench` and `llama-perplexity` are runtime/build
  dependencies.  The Gemma 4 graph, hybrid SWA/full KV and `draft-mtp` support
  come from llama.cpp.  arc-gemma supervises and proxies the engine; it does
  not claim authorship of those components.

## basalt

- Repository: <https://github.com/jesdga95/basalt>
- License: MIT
- Use: architecture notes for Gemma 4 26B-A4B (layer split, assistant drafter,
  MTP), the draft-window cost/acceptance policy idea, and the live monitor /
  expert-tier presentation that inspired the dashboard.  No source code is
  copied.

## Strata

- Repository: <https://github.com/Niko1221/Strata>
- License: MIT
- Use: expert-tier and residency terminology, the Intel Arc guidance (leave
  ~1.5 GB free; do not over-allocate), the hybrid KV/SWA budget approach, and
  the Battlemage int8 DPAS fused-expert kernel as the model for the roadmap.
  No source code is copied.

## Intel oneAPI / Level Zero

- The roadmap's SYCL/ESIMD path would use Intel's DPC++ compiler and Level Zero
  runtime, both under their own licenses.

## Model and drafter

- The source GGUF and the `gemma4-assistant` MTP drafter are **not** distributed
  with this repository.  They remain under the terms of their respective
  publishers.  `*.gguf`, `models/`, `*.imatrix` and logs are ignored by git.

## MIT license text

The MIT license text applicable to the above MIT projects is reproduced in
[`LICENSE`](../LICENSE).  Please consult each upstream repository for its
complete notices and contributor list.
