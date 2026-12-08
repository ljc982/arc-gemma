# Packs

arc-gemma is a model-specific runtime.  The pack is the model.

Source file: `Gemma4-26B-A4B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf`
(16.8 GB).  It is a dynamic quant: expert gate/up are Q4_K, expert down is
Q8_0/Q5_1, the token embedding is Q6_K.  The expert down tensor has K=704, so
K-quants (256-element blocks) cannot represent it; block-32 formats are required.

## Profiles

| Profile | Expert gate/up | Expert down | Token emb | Size | Resident on B580 | PPL | Speed |
| --- | --- | --- | --- | ---: | --- | ---: | ---: |
| **speed** | Q2_K | Q2_0 | Q4_K | 8.01 GiB | yes | 39.5 | 93.8 / 104.7 MTP |
| `tight` | Q2_K | Q4_0 on 5 layers, Q2_0 on 25 | Q4_K | 8.34 GiB | lean desktop only | 37.8 | 93.9 / 105.8 MTP |
| `quality` (`balanced`) | Q2_K | Q4_0 all 30 | Q4_K | 10.00 GiB | **no** | 19.5 | 13.9 |
| `q3` | Q3_K | Q2_0 | Q4_K | 9.45 GiB | no | 38.4 | 23.6 |
| `iq2` | IQ2_XXS | Q4_0 | Q4_K | 9.00 GiB | yes | not measured | 24.2 (slow IQ kernel) |
| `iq3` | IQ3_XXS | Q2_0 | Q4_K | ~8.9 GiB | yes | not measured | slow IQ kernel |
| `reference` | source | source | source | 15.63 GiB | CPU offload | 21.0 | 19.8 |

`PPL` is measured on `docs/ppl.txt` at 1,024 context, 2 chunks.  `Speed` is
`llama-bench` tg128 (plain / 2-draft MTP where noted), except the reference row
which uses 14 CPU MoE layers.

## What fits

With the dashboard/desktop UI active, the B580 gives a Vulkan process about
**8.0 GiB of dedicated VRAM** before the driver begins spilling.  The planner
reserves 2.5 GiB and refuses anything above that.  Measured:

- 8.01 GiB: resident (speed)
- 8.34 GiB: resident only with a lean desktop; spills with the dashboard active
- 8.42 GiB: resident (but the Q3_K attention experiment destroyed quality)
- 8.54 GiB: spills
- 8.67 GiB: spills

If you close the browser and disable GPU acceleration, the `tight` pack may fit;
re-run `arc doctor` and check `/api/stats` shared memory.  Do not assume.

The MTP drafter is 252 MB.  It can be quantized to Q2_K (see below) to save
~100 MB, which helps a tight budget; the target model still verifies every
emitted token.

## Build the speed pack

```powershell
python -m arc pack `
  --source "D:\download\Gemma4-26B-A4B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf" `
  --profile speed `
  --out "D:\models\gemma4-26b-a4b-arcspeed-lite.gguf" `
  --engine-dir "D:\llama.cpp"
```

Types:

```
--tensor-type ffn_gate_up_exps=q2_K
--tensor-type ffn_down_exps=q2_0
--token-embedding-type q4_K
```

The `tight` profile adds a per-layer override:

```
--tensor-type "blk\.(0|5|11|23|29)\.ffn_down_exps=q4_0"
--tensor-type ffn_down_exps=q2_0
```

## Build the quality pack (spills on 12 GB)

```powershell
python -m arc pack --source <source.gguf> --profile quality `
  --out D:\models\gemma4-26b-a4b-arcbalanced.gguf
```

This is the pack that matches the source PPL (19.5).  It is 10.0 GiB and spills
on a 12 GB B580; decode falls to 13.9 t/s.  Use it only on a 16 GB+ card, or as
a quality reference.

## Quantize the MTP drafter (optional)

```powershell
llama-quantize --allow-requantize --token-embedding-type q2_K `
  mtp-gemma-4-26B-A4B-it.gguf mtp-gemma-4-26B-A4B-it-q2.gguf Q2_K 6
```

The Q2_K drafter is 152 MB instead of 252 MB.  Draft acceptance drops slightly
(82/154 vs 83/150 on the benchmark prompt) but the target still verifies every
token, so output quality is unchanged.

## Importance matrix (IQ profiles)

IQ2_XXS/IQ3_XXS require an imatrix:

```powershell
llama-imatrix -m gemma4-26b-a4b-arcspeed-lite.gguf -f calibration.txt `
  -o gemma4-26b-a4b.imatrix --chunks 64 -c 512 -b 512 -ub 256 `
  -ngl 99 -ncmoe 0 -fa 1 -t 6

llama-quantize --allow-requantize --imatrix gemma4-26b-a4b.imatrix `
  --tensor-type ffn_gate_up_exps=iq2_xxs `
  --tensor-type ffn_down_exps=q4_0 `
  --token-embedding-type q4_K `
  source.gguf out.gguf Q4_K_M 6
```

The imatrix and calibration text are not committed.  IQ2_XXS is resident at
9.0 GiB but its Vulkan dequant path is slow (24 t/s), so it is not the default.
It may become useful after a custom IQ kernel.

## Verification

```powershell
python -m arc verify --model <pack>
```

Checks architecture `gemma4`, required tensors, actual expert types and size.
The server additionally runs the residency planner and refuses a spill unless
`--force` is passed.

## Why these types?

- **gate/up** has K=2816 (divisible by 256), so Q2_K/Q3_K/IQ2/IQ3 are possible.
  This is the largest expert tensor.
- **down** has K=704, so only block-32 formats work: Q4_0, Q5_0, Q2_0, IQ4_NL.
  Q4_0 on all 30 layers is 10.0 GiB total and spills; Q4_0 on 5 layers + Q2_0
  on 25 fits at 8.34 GiB but is tight with the desktop.
- **token embedding** is tied to the 262,144-way output head.  Keep it Q4_K or
  better; Q3_K raises PPL sharply.
- **attention and shared FFN** are only ~1.0 GiB total.  Q3_K here raised PPL
  from 29.9 to 42.4; keep them Q4_K.

## What not to do

- Do not use `--n-cpu-moe` to make a pack fit.  Two CPU MoE layers collapsed
  decode from 93.8 to 3.1 t/s in our tests.
- Do not raise `-ub` above 256/512 without re-running the planner.
- Do not compare a Q2_0-down pack with a Q4_0-down pack on speed alone; the
  quality gap is ~1.8x PPL.
