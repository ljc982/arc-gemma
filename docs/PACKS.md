# Packs

arc-gemma is a model-specific runtime.  The pack is the model.

The source file is
`Gemma4-26B-A4B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf` (16.8 GB).
It is a dynamic quant: expert gate/up are Q4_K, expert down is Q8_0/Q5_1, the
token embedding is Q6_K.  The expert down tensor has K=704, so K-quants
(256-element blocks) cannot represent it; block-32 formats are required.

## Profiles

| Profile | Expert gate/up | Expert down | Token emb | Expected size | Residency on B580 | Quality |
| --- | --- | --- | --- | ---: | --- | --- |
| `speed` | Q2_K | Q2_0 | Q4_K | 8.0 GiB | all resident | lowest; repetition risk |
| `iq2` | IQ2_XXS | Q4_0 | Q4_K | ~8.7 GiB | all resident | best down per byte; needs imatrix |
| `iq3` | IQ3_XXS | Q2_0 | Q4_K | ~8.7 GiB | all resident | better gate/up; needs imatrix |
| `q3` | Q3_K | Q2_0 | Q4_K | 9.45 GiB | partial spill | not recommended on 12 GB |
| `balanced` | Q2_K | Q4_0 | Q4_K | 10.0 GiB | spills | not usable without CPU offload |
| `reference` | source | source | source | 15.6 GiB | CPU offload only | reference |

Sizes are GiB (`2^30`).  The B580's usable dedicated window is about 9.6 GiB
with the desktop running; the planner reserves another 1.5 GiB.

## Build

```powershell
python -m arc pack `
  --source "D:\download\Gemma4-26B-A4B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf" `
  --profile speed `
  --out "D:\models\gemma4-26b-a4b-arcspeed.gguf" `
  --engine-dir "D:\llama.cpp"
```

Options must come **before** the model path when calling `llama-quantize`
directly.  `arc pack` handles that; if you copy the command, keep the order.

## Importance matrix (IQ profiles)

IQ2_XXS, IQ3_XXS and other i-quants require an imatrix.  Build one on a
representative text sample.  The repository's `scripts/make_calibration.py`
concatenates the project docs and any extra text you give it.  Then:

```powershell
llama-imatrix `
  -m gemma4-26b-a4b-arcspeed-lite.gguf `
  -f calibration.txt `
  -o gemma4-26b-a4b.imatrix `
  --chunks 64 -c 512 -b 512 -ub 256 -ngl 99 -ncmoe 0 -fa 1 -t 6

llama-quantize --allow-requantize --imatrix gemma4-26b-a4b.imatrix `
  --tensor-type ffn_gate_up_exps=iq2_xxs `
  --tensor-type ffn_down_exps=q4_0 `
  --token-embedding-type q4_K `
  source.gguf out.gguf Q4_K_M 6
```

The imatrix in this repository is **not** committed.  Calibration text is also
not a model and may be regenerated.

## Verification

```powershell
python -m arc verify --model <pack>
```

Checks:
- architecture is `gemma4`;
- required tensors exist;
- reports the actual expert tensor types and total size;
- flags a pack whose expert types do not match the profile.

The server additionally runs the residency planner.  A pack that does not fit
is refused unless `--force` is passed; there is no silent spill.

## Why these types?

- **gate/up** has K=2816 (divisible by 256), so it can use Q2_K, Q3_K, IQ2_XXS,
  IQ3_XXS.  This is 2/3 of the expert bytes.
- **down** has K=704, so it can only use block-32 formats: Q4_0, Q5_0, Q2_0,
  IQ4_NL.  Q4_0 is the best quality that still fits; Q2_0 is the speed choice.
- **token embedding** is tied to the output head and is 262,144 × 2,816.  Keep
  it at Q4_K or better; Q2/Q3 here hurts every token.
- **attention and shared FFN** are only ~0.8 GB total; do not quantize them
  below Q4_K.  The speed gain is small and the quality cost is large.

## What not to do

- Do not use `--n-cpu-moe` to "fit" a pack on this machine.  Two CPU MoE layers
  collapsed measured decode from 93.8 to 3.1 tok/s in our tests, because the
  CPU path in the Vulkan build is not the target.
- Do not raise `-ub` above 512 without re-running `arc doctor`; the scratch can
  cross the dedicated budget.
- Do not compare a `--no-kv-offload` run with a `q8_0` KV run.  The KV policy
  changes both memory and speed.
