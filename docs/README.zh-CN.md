# arc-gemma · 中文说明

**专门为 Gemma 4 26B-A4B（30 层、128 专家、top-8）和 Intel Arc B580 12GB 设计的推理运行时。**

原版 `Q4_K_M` GGUF 有 16.8GB，而 B580 的可用专用显存约 9.5GB。llama.cpp 会把
溢出的权重静默放进共享内存，decode 只有 **19.8 tok/s**。arc-gemma 的做法是：

1. **针对这个模型重新打包**：专家 gate/up 用 Q2_K，专家 down 用 Q2_0（K=704
   不能用 K-quant），注意力/共享 FFN/词嵌入保持 Q4_K；
2. **启动前做显存预算**：读取 GGUF 元数据，计算 25 层 SWA + 5 层 full attention
   的 KV、Vulkan scratch、MTP 权重，拒绝任何会溢出的配置；
3. **MTP 投机解码**：使用模型自带的 4 层 `gemma4-assistant` drafter，目标模型
   一次 verify 整条 draft 链；
4. **可视化监控**：参考 basalt / Strata 的监控页，显示 decode/prefill 速度、
   每个 draft 位置的接受率、显存、slot、请求历史、30×128 专家驻留图。

## 实测（B580 12GB，Ryzen 5 5600，16GB RAM）

| 配置 | pp512 | decode |
| --- | ---: | ---: |
| 原版 Q4_K_M，14 层 MoE 放 CPU | 146.3 t/s | 19.8 t/s |
| **speed pack（8.0 GiB，全部驻留）** | **1,859.4 t/s** | **93.8 t/s** |
| **speed pack + MTP** | — | **127.6 t/s**（接受率 61.7%） |

9.45 GiB 的 pack 只有 23.6 t/s，10.0 GiB 只有 13.9 t/s：在这张卡上，最后
1.4 GiB 权重会吃掉 80% 的 decode 性能。arc-gemma 的 planner 就是为这件事存在的。

## 快速开始

```powershell
git clone https://github.com/ljc982/arc-gemma
cd arc-gemma

python -m arc doctor --engine-dir "D:\path\to\llama.cpp" --models-dir "D:\path\to\models"

python -m arc pack `
  --source "D:\download\Gemma4-26B-A4B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf" `
  --profile speed --engine-dir "D:\path\to\llama.cpp"

python -m arc serve `
  --model "D:\path\to\models\gemma4-26b-a4b-arcspeed.gguf" `
  --mtp "D:\path\to\models\mtp-gemma-4-26B-A4B-it.gguf" `
  --engine-dir "D:\path\to\llama.cpp" --ctx 8192 --open
```

打开 `http://127.0.0.1:8080`。OpenAI 兼容接口：
`/v1/chat/completions`；Anthropic 兼容接口：`/v1/messages`。

## 重要说明

- **仓库不包含模型**。`*.gguf`、`models/`、`*.imatrix` 都在 `.gitignore` 中。
  源模型和 MTP drafter 需要自备。
- 质量优先时使用 `iq2`（Q4_0 down）或 `iq3`（IQ3_XXS gate/up），两者都需要
  imatrix；`speed` pack 的 2.6bpw 专家会有明显质量损失。
- 当前计算核心是 llama.cpp Vulkan；arc-gemma 增加的是“模型专用打包 + 显存
  规划 + MTP 调度 + 控制面/监控”。下一步是 fused Vulkan MoE 与自适应 MTP。

## 参考项目

- [basalt](https://github.com/jesdga95/basalt)：Gemma 4 架构、assistant drafter、
  draft-window 策略、专家 tier 与监控页面的重要参考。
- [Strata](https://github.com/Niko1221/Strata)：专家缓存/驻留、Intel Arc 的
  “预留 1.5GB”经验、SWA/full 混合 KV、Battlemage int8 DPAS 融合专家内核。

两个项目都是 MIT；本项目不复制其源码，只在文档与设计上引用，详见
[THIRD_PARTY_LICENSES.md](../THIRD_PARTY_LICENSES.md)。

## 许可

MIT。模型权重与 MTP drafter 不随仓库分发。
