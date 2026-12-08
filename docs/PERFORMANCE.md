# Performance

All numbers below were measured on the machine in [`DESIGN.md`](DESIGN.md):
Intel Arc B580 12 GB, Ryzen 5 5600, 16 GiB DDR4, Windows 11, Intel driver
32.0.101.9175, llama.cpp 0.9.0 Vulkan build.

## 1. Headline

| Configuration | pp512 | decode | Relative decode |
| --- | ---: | ---: | ---: |
| source Q4_K_M, 14 MoE layers on CPU | 146.3 | 19.8 | 1.0x |
| **speed pack, all resident** | **1,859.4** | **93.8** | **4.7x** |
| **speed pack + MTP** | — | **127.6** | **6.4x** |

- `pp512`: prompt processing, 512 tokens.
- `decode`: `llama-bench` tg128 (first row tg32).
- MTP row: `llama-server`, 38-token chat prompt, 160 generated tokens,
  `draft-mtp`, `n_max=4`, greedy. It includes the first-token prefill, so the
  steady decode rate is slightly higher.

## 2. The spill cliff

```
weights (GiB)   decode (tok/s)
 8.01            93.8     all resident
 9.45            23.6     partial spill
10.00            13.9     spill
10.18            13.8     spill
12.36             8.5     heavy spill
15.63*           19.8     *14 MoE layers deliberately on CPU
```

GPU adapter memory sampled during the 10.18 GiB run:

```
peak dedicated  9,830 MiB
peak shared     2,017 MiB
```

The driver's dedicated budget on this machine is approximately 9.6 GiB for a
single process (with the desktop running).  The planner reserves 1.5 GiB and
refuses configurations above `free - 1536`.

## 3. Prefill

Prefill is not the bottleneck once the pack is resident.  The speed pack reads
512 tokens at 1,859 tok/s.  The first request after model load is slower because
the Vulkan shaders compile; the server log shows the warm-up.  The dashboard
reports steady-state throughput from the engine's Prometheus gauges, not the
first request.

For long prompts, llama.cpp chunks the prefill by the physical ubatch.  We use
`-ub 256` or `-ub 512` depending on the pack:
- 8.0 GiB pack: `-ub 512` leaves ~2.9 GiB headroom.
- 8.7 GiB packs: `-ub 256` leaves ~0.9 GiB headroom and avoids spill.
- Never raise `-ub` to make prefill faster without re-checking residency; the
  scratch buffer can push the allocation into shared memory.

## 4. MTP

The MTP drafter is the model's own 4-layer `gemma4-assistant` head.  It is
loaded with `--spec-type draft-mtp --spec-draft-n-max 4`.

| Metric | Value |
| --- | ---: |
| draft tokens offered | 183 |
| accepted | 113 |
| acceptance rate | 61.7% |
| verification rounds | 59 |
| mean accepted length | 2.83 tokens |
| decode with MTP | 127.6 tok/s |
| decode without MTP | 93.8 tok/s |

The per-position acceptance is exposed as
`llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="i"}` and shown
in the dashboard.  A fixed window of 4 is not necessarily optimal on this model;
the roadmap is to port basalt's `DraftPolicy` cost model and choose the window
per round.

## 5. Quality

Quality is a separate axis from speed.  The 8.0 GiB speed pack uses Q2_0 for the
expert down projection, which is visibly lossy on some prompts.  The IQ packs
are built with an importance matrix and should be preferred when quality
matters.  Measure with:

```powershell
python -m arc ppl --model <pack> --text docs/ppl.txt --ctx 2048 --chunks 4
```

The repository records the measured PPL for every pack in `bench/results/`.
Do not compare packs built with different calibration text.

## 6. Reproduce

```powershell
# residency sweep
python -m arc bench --model <pack> --pp 512 --tg 128 --reps 3

# raw llama-bench invocation used above
llama-bench -m <pack> -ngl 99 -ncmoe 0 -p 512 -n 128 -r 1 -fa 1 -ub 256 -t 6 -ctk q8_0 -ctv q8_0

# MTP server measurement
python -m arc serve --model <pack> --mtp <mtp> --ctx 4096 --ubatch 256 --n-max 4
curl http://127.0.0.1:8080/v1/chat/completions ...
```

`bench/results/` contains the raw JSON for each run, including the GPU name and
the exact command line.
