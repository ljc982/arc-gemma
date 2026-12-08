# Performance

Measured on: Intel Arc B580 12 GB, Ryzen 5 5600, 16 GiB DDR4, Windows 11, Intel
driver 32.0.101.9175, llama.cpp 0.9.0 Vulkan build.

## 1. Headline

| Configuration | pp512 | decode | Relative decode |
| --- | ---: | ---: | ---: |
| source Q4_K_M, 14 MoE layers on CPU | 146.3 | 19.8 | 1.0x |
| **speed pack, all resident** | **1,859.4** | **93.8** | **4.7x** |
| **speed pack + 2-draft MTP** | — | **104.7** | **5.3x** |

- `pp512`: prompt processing, 512 tokens (`llama-bench`).
- decode: `llama-bench` tg128.
- MTP: `llama-server`, 34-token prompt, 160 generated tokens, `draft-mtp`,
  `n_max=2`, temperature 0, `reasoning_effort: none`. 83 accepted / 150 drafted
  (55.3%).
- The 4-draft window measured 89.7 t/s on the same prompt (93/263 accepted,
  35.4%). This is why the default is 2.
- The 8.34 GiB `tight` pack measured 93.9 t/s plain / 105.8 MTP when the desktop
  was lean; with the dashboard/desktop UI active it spills. The 8.01 GiB pack is
  the robust default.

## 2. The residency cliff

```
weights (GiB)   decode (tok/s)   verdict
 8.01            93.8            all resident (speed)
 8.34            93.9            resident only with a lean desktop (tight)
 8.42            91.1            resident, but Q3_K attention/emb destroyed quality
 8.54            24.6            spills
 8.67            23.8            spills
 9.00            24.2            fits, but IQ2_XXS kernels are slow
 9.45            23.6            partial spill
10.00            13.9            spill
12.36             8.5            heavy spill
15.63*           19.8            *14 MoE layers deliberately on CPU
```

The threshold is not the nominal 12 GB.  With the desktop and a browser running,
the B580 gives a single Vulkan process roughly **8.0–8.4 GiB of dedicated
memory** before the driver backs allocations with shared system memory.  Free
VRAM as reported by Vulkan (11.4 GiB) is not the usable budget.

Sample of the 8.67 GiB mix10 run:

```
peak dedicated  9,299 MiB   (includes desktop)
peak shared     1,036 MiB
```

`arc/plan.py` reserves **2.5 GiB** for the desktop, driver and shader/compute
buffers.  That reserve is calibrated to this machine: the 8.01 GiB speed pack
plus MTP fits; the 8.34 GiB pack does not when the dashboard/desktop is using
GPU, and the 8.67 GiB pack definitely does not.

## 3. Quality

Perplexity on [`ppl.txt`](ppl.txt), 1,024-token context, 2 chunks, q8_0 KV:

| Pack | Expert gate/up | Expert down | Size | PPL |
| --- | --- | --- | ---: | ---: |
| source Q4_K_M | Q4_K | Q8_0/Q5_1 | 15.63 GiB | 20.98 |
| quality | Q2_K | Q4_0 all 30 | 10.00 GiB | **19.46** |
| tight | Q2_K | Q4_0 5 / Q2_0 25 | 8.34 GiB | 37.82 |
| mix10 | Q2_K | Q4_0 10 / Q2_0 20 | 8.67 GiB | 29.85 |
| mix10a3 | Q2_K | Q4_0 10 / Q2_0 20, Q3_K attn/shared | 8.42 GiB | 42.43 |
| mix10q3 | Q2_K | Q4_0 10 / Q2_0 20, Q3_K attn/emb | 8.33 GiB | 46.54 |
| q3lite | Q3_K | Q2_0 all 30 | 9.45 GiB | 38.37 |
| **speed** | **Q2_K** | **Q2_0 all 30** | **8.01 GiB** | **39.55** |

The lesson: **the expert down projection dominates quality**.  Q2_0 down costs
~1.8x PPL no matter how good the gate/up is.  Q4_0 down matches the source even
with Q2_K gate/up.  The 5-layer tight mix is a small improvement over pure
Q2_0; the 10-layer mix is much better but 0.33 GiB too large.  Q3_K on
attention/embedding is not a viable way to buy the last 0.3 GiB.

## 4. MTP

| Pack | Window | Drafted | Accepted | Accept rate | Decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| speed | off | — | — | — | 93.8 |
| speed | 2 | 150 | 83 | 55.3% | **104.7** |
| speed | 4 | 263 | 93 | 35.4% | 89.7 |
| tight | 2 | 146 | 85 | 58.2% | 105.8 |

The per-position acceptance is in `/metrics`:

```
llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="0"}
llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="1"}
...
```

A 2-draft window stays where the acceptance is high.  The roadmap item is an
adaptive window (basalt's cost model) instead of a fixed default.

## 5. Prefill

The speed pack reads 512 tokens at **1,859 tok/s**.  The first request after
model load includes Vulkan shader compilation and is slower; the dashboard uses
the engine's steady-state Prometheus gauges.

Prefill scratch grows with `-ub`.  The speed pack is tested at `-ub 128/256`; at
`-ub 512` with MTP and 4K-8K context the planner may autotune down to stay
resident.  Raising `-ub` without re-planning is the fastest way to reintroduce
the spill.

## 6. Reproduce

```powershell
# residency / speed
python -m arc bench --model <pack> --pp 512 --tg 128 --reps 3

# raw invocation
llama-bench -m <pack> -ngl 99 -ncmoe 0 -p 512 -n 128 -r 1 -fa 1 -ub 256 -t 6 -ctk q8_0 -ctv q8_0

# MTP server
python -m arc serve --model <pack> --mtp <mtp> --ctx 2048 --ubatch 128 --n-max 2
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" `
  -d '{"messages":[{"role":"user","content":"..."}],"max_tokens":160,"stream":false}'

# quality
python -m arc ppl --model <pack> --text docs/ppl.txt --ctx 1024 --chunks 2
```

Raw JSON lives in `bench/results/`.
