# Troubleshooting

## Decode is 10–25 tok/s instead of ~90

The pack is spilling.  Check `/api/stats` → `vram.shared_mib` or run the
residency sweep in [`BENCHMARK_PROTOCOL.md`](BENCHMARK_PROTOCOL.md).

- Use `speed`/`iq2`/`iq3`, not `balanced`/`q3`, on a 12 GB B580.
- Lower `--ctx` and `--ubatch`.
- Close GPU-heavy applications (browsers with hardware acceleration, games,
  video players) before measuring.  They shrink the dedicated budget.
- Do not use `--n-cpu-moe`.  It is dramatically slower on this Vulkan build.

## `arc serve` refuses to start: "pack does not fit dedicated VRAM"

That is the spill guard.  It means `weights + KV + scratch + MTP > free - 2.5 GiB`.
Options:

1. Build a smaller pack (`speed`, `iq2`, `iq3`).
2. Lower `--ctx`.
3. Lower `--ubatch`.
4. If you are sure the desktop has released memory, re-run `arc doctor` to get
   a fresh free figure.
5. `--force` exists, but it bypasses the one check that makes the runtime fast.

## `llama-server not found`

Pass `--engine-dir` pointing at the llama.cpp checkout or at the build output
directory.  `arc doctor` searches `build-vulkan/bin/Release`,
`build-vulkan/bin`, `build/bin/Release`, `build/bin`, and `PATH`.

## MTP is not used

- Pass `--mtp <mtp-gemma-4-26B-A4B-it.gguf>`.
- The server log should contain `draft-mtp` and a `spec_decode` metric should
  become non-zero after the first request.
- The drafter must match the target architecture.  The 12B drafter will not
  work with the 26B target.
- `llama-cli` in this build builds its draft context without `ctx_other`; use
  the server/control plane instead.

## The first request is slow

Vulkan shader compilation happens on the first prefill.  The second request is
the steady-state number.  The dashboard shows the steady-state gauges from
`/metrics`.

## Chat content is empty or only reasoning

Gemma 4 writes a thought channel.  The dashboard displays
`reasoning_content` separately.  Toggle "thinking" off, or set
`reasoning_effort: "none"` in the request.  If the content is still empty, check
the pack quality: a 2.0 bpw expert pack can produce degenerate output on some
prompts.

## The model repeats itself

This is a quality problem, not a speed problem.  The speed pack uses Q2_0 for
the expert down projection.  Build `iq2` (Q4_0 down) with an imatrix and compare
PPL; see [`PACKS.md`](PACKS.md).

## Port already in use

The dashboard defaults to `8080`, the engine to `8099`.  Change with `--port`
and `--engine-port`.  The control plane refuses to start if the engine port is
busy rather than silently attaching to a different process.

## Windows GPU counters are empty

The dashboard uses `Get-Counter '\GPU Adapter Memory(*)\...'`.  Some systems
disable the GPU performance counters.  The engine metrics still work; only the
VRAM panel will show zeros.  `arc doctor` still reports the Vulkan free memory.
