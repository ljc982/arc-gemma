# Benchmark protocol

## Machine

Record before every run:

- GPU name, driver version, Vulkan API version
- GPU total/free MiB (`llama-bench --list-devices`)
- CPU, RAM, storage
- llama.cpp commit/build and flags
- Windows power plan and whether the desktop compositor is active

The reference results were measured with a B580 12 GB, driver 32.0.101.9175,
Ryzen 5 5600, 16 GiB DDR4, Windows 11, balanced power plan.

## Residency sweep

The point of the sweep is to find the largest pack that stays in **dedicated**
VRAM.  Do not trust the model's nominal size; sample adapter memory.

```powershell
llama-bench -m <pack> -ngl 99 -ncmoe 0 -p 512 -n 128 -r 1 `
  -fa 1 -ub 256 -t 6 -ctk q8_0 -ctv q8_0
```

While it runs, sample:

```powershell
Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage' |
  Select-Object -ExpandProperty CounterSamples |
  Sort-Object CookedValue | Select-Object -Last 1

Get-Counter '\GPU Adapter Memory(*)\Shared Usage' |
  Select-Object -ExpandProperty CounterSamples |
  Sort-Object CookedValue | Select-Object -Last 1
```

A pack is "resident" only when shared usage stays near the idle baseline.  A
growing shared number during decode means spill, even if llama.cpp reports
success.

## MTP

Use the server, not llama-bench (llama-bench does not exercise drafting):

```powershell
python -m arc serve --model <pack> --mtp <mtp> --ctx 4096 --ubatch 256 --n-max 4
```

Then send a fixed request with `stream: false` so the response includes
`timings`:

```json
{"messages":[{"role":"user","content":"Explain MoE inference in three paragraphs."}],
 "max_tokens":160,"temperature":0}
```

Record `predicted_per_second`, `draft_n`, `draft_n_accepted`, and
`prompt_per_second`.  Run three times; report the second and third (the first
request compiles shaders).

## Perplexity

Use a held-out text file, the same `ctx`, `chunks` and KV type for every pack:

```powershell
llama-perplexity -m <pack> -f ppl.txt -c 2048 -b 512 -ub 256 `
  -ngl 99 -ncmoe 0 -fa 1 -ctk q8_0 -ctv q8_0 -t 6 --chunks 4
```

The source Q4_K_M pack cannot run all-resident; use `-ncmoe 14` and label it as
a CPU-offload reference.  PPL comparisons between packs built from different
imatrix/calibration text are invalid.

## Reporting

Every result in `bench/results/` is a JSON file with:

```json
{
  "model": "...",
  "gpu": {"name": "...", "total_mib": 12190, "free_mib": 11421},
  "pp": 512,
  "tg": 128,
  "ctx": 4096,
  "ubatch": 256,
  "kv": "q8_0",
  "timestamp": "...",
  "results": [ ... llm-bench rows ... ]
}
```

PPL results additionally contain `ppl`, `ctx`, `chunks`.

## Reproducibility rules

- Keep the source GGUF hash.
- Keep the exact quantize command in the pack manifest (`*.arc.json`).
- Do not compare runs with different `-ub`, KV type, context or MTP settings.
- Report spills.  A number measured while the pack spills is a measurement of
  the spill, not of the pack.
