# arc-gemma · 中文说明

**专门为 Gemma 4 26B-A4B（30 层、128 专家、top-8）和 Intel Arc B580 12GB 设计的推理运行时。**

原版 `Q4_K_M` GGUF 有 16.8GB，而 B580 的可用专用显存约 8.4–9.3GB。llama.cpp 会把
溢出的权重静默放进共享内存，decode 只有 **19.8 tok/s**。arc-gemma 的做法是：

1. **针对这个模型重新打包**：专家 gate/up 用 Q2_K，专家 down 用 Q2_0（K=704
   不能用 K-quant）；`tight` 包在 0/5/11/23/29 层把 down 换成 Q4_0；注意力/
   共享 FFN/词嵌入保持 Q4_K；
2. **启动前做显存预算**：读取 GGUF 元数据，计算 25 层 SWA + 5 层 full attention
   的 KV、Vulkan scratch、MTP 权重，预留 1.9GB 给桌面/驱动，拒绝任何会溢出的配置；
3. **MTP 投机解码**：使用模型自带的 4 层 `gemma4-assistant` drafter，目标模型
   一次 verify 整条 draft 链；默认 2-draft 窗口；
4. **可视化监控**：参考 basalt / Strata 的监控页，显示 decode/prefill 速度、
   每个 draft 位置的接受率、显存、slot、请求历史、30×128 专家驻留图。

## 实测（B580 12GB，Ryzen 5 5600，16GB RAM）

| 配置 | pp512 | decode | PPL |
| --- | ---: | ---: | ---: |
| 原版 Q4_K_M，14 层 MoE 放 CPU | 146 t/s | 19.8 t/s | 21.0 |
| **speed pack（8.01 GiB，全部驻留）** | **1,859 t/s** | **93.8 t/s** | **39.5** |
| **speed pack + 2-draft MTP** | — | **104.7 t/s** | — |
| tight pack（8.34 GiB） | 1,848 t/s | 93.9 t/s | 37.8 |
| quality pack（10.0 GiB） | 270 t/s | 13.9 t/s | 19.5 |

结论很直接：在这张卡上，**最后 0.3 GiB 权重可能吃掉 75% 的 decode 性能**。
8.54 GiB 的 pack 只有 24.6 t/s；8.34 GiB 的 tight 包在桌面占用 GPU 时可能溢出；
8.01 GiB 的 speed 包是稳定的默认选择。

质量是另一条轴：纯 Q2_0 专家 down 的 PPL 是 39.5，5 层 Q4_0 的混合是 37.8，
全部 Q4_0 是 19.5（但 10.0 GiB 会溢出）。`speed` 是速度优先，不是 Q4 质量。

## 快速开始

```powershell
git clone https://github.com/ljc982/arc-gemma
cd arc-gemma

python -m arc doctor --engine-dir "D:\path\to\llama.cpp" --models-dir "D:\path\to\models"

python -m arc pack `
  --source "D:\download\Gemma4-26B-A4B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf" `
  --profile speed --out "D:\path\to\models\gemma4-26b-a4b-arcspeed-lite.gguf" `
  --engine-dir "D:\path\to\llama.cpp"

python -m arc serve `
  --model "D:\path\to\models\gemma4-26b-a4b-arcspeed-lite.gguf" `
  --mtp "D:\path\to\models\mtp-gemma-4-26B-A4B-it.gguf" `
  --engine-dir "D:\path\to\llama.cpp" --ctx 4096 --ubatch 256 --n-max 2 --open
```

打开 `http://127.0.0.1:8080`。OpenAI 兼容接口：
`/v1/chat/completions`；Anthropic 兼容接口：`/v1/messages`。

## 重要说明

- **仓库不包含模型**。`*.gguf`、`models/`、`*.imatrix` 都在 `.gitignore` 中。
  源模型和 MTP drafter 需要自备。
- 质量优先时使用 `quality` pack（PPL 19.5），但它需要 16GB+ 显卡；12GB B580
  上会溢出，decode 只有 13.9 t/s。
- `iq2` 可以驻留（9.0 GiB），但 Vulkan 的 IQ2 反量化内核很慢（24 t/s）。
- 当前计算核心是 llama.cpp Vulkan；arc-gemma 增加的是“模型专用打包 + 显存
  规划 + MTP 调度 + 控制面/监控”。下一步是 fused Vulkan MoE、自适应 MTP 窗口
  和按专家剪枝/混合精度。

## 参考项目

- [basalt](https://github.com/jesdga95/basalt)：Gemma 4 架构、assistant drafter、
  draft-window 策略、专家 tier 与监控页面的重要参考。
- [Strata](https://github.com/Niko1221/Strata)：专家缓存/驻留、Intel Arc 的
  “预留显存”经验、SWA/full 混合 KV、Battlemage int8 DPAS 融合专家内核。

两个项目都是 MIT；本项目不复制其源码，只在文档与设计上引用，详见
[THIRD_PARTY_LICENSES.md](../THIRD_PARTY_LICENSES.md)。

## 许可

MIT。模型权重与 MTP drafter 不随仓库分发。
