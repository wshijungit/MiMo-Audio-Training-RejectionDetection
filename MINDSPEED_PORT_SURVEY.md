# MiMo-Audio → MindSpeed（昇腾）移植路径调研

> 调研日期：2026-08-14 · 调研对象：`~/workspace/Mimo-megatron`（liuzhaoci 的 CtrlTTSv2 主线仓库）
> 的 `Megatron-LM/examples/xiaomi_mimo_audio/`
>
> **目的**：把 MiMo-Audio 的 Megatron 实现跑到昇腾 NPU 上。
>
> **背景更正**：本仓库 `ENV_SURVEY.md` §4
> 估「语音生成侧无先例、需 1-2 周自研 megatron 模块，合计 2-4 周」。**该估算是在不知道
> `Mimo-megatron` 存在的前提下做出的**。该仓库已有完整的 MiMo Megatron 实现，那部分工作量应剔除。

---

## 0. 结论速览

| 问题 | 答案 |
|---|---|
| MiMo 的 Megatron 实现要不要写？ | **不用**。`model.py` 已完整实现（含 8 路 RVQ head、delay pattern、双 loss） |
| 移植的真正内容是什么？ | 让**现有实现**跑上 NPU：MindSpeed 版本对齐 + 算子验证 + 启动方式切换 |
| 最大风险 | **megatron-core 0.16.1 与 MindSpeed 的版本匹配**，以及 `Mimo-megatron` 对 vendored megatron 的本地修复会不会被 MindSpeed 补丁覆盖 |
| 结构上有利的地方 | 语音生成侧是纯 torch 模块，**不走 Megatron 并行**，天然避开移植中最易出事的部分 |
| 前置动作 | **先在 CUDA 上确认 baseline 能跑**，再动移植——否则出问题分不清是移植引入的还是原本就有 |

---

## 1. 已有什么（无需重写）

`Megatron-LM/examples/xiaomi_mimo_audio/model.py` 中的 `MimoAudioModel(MegatronModule)`：

```
delay_pattern / group_size / audio_channels        参数化齐全
speech_embeddings          = ModuleList(8)         8 路码本 embedding
local_transformer          = _PlainQwen2Stack      深度解码器
local_transformer_lm_heads = ModuleList(8)         8 个 RVQ 输出头
input_ids 布局              [B, 9, T*group_size]    与 HF 侧一致
_text_loss / _speech_loss                          含权重 (100,12,8,6,4,2,2,1,1)
```

配套齐全：

| 项 | 位置 |
|---|---|
| 权重转换（双向） | `loaders/hf_mimo_audio_to_mcore.py`、`loaders/mcore_mimo_audio_to_hf.py` |
| LoRA 合并 | `loaders/merge_lora_to_hf.py` |
| 训练 / 导出步骤 | `steps/train_megatron.sh`、`steps/export_hf.sh` |
| 数据准备 | `local/*_data_prep.py`（多个 recipe） |
| 客观评测 | `score_wer.sh`、`score_sim.sh` |

**并且做过 HF↔Megatron 的 forward parity 验证**（`Notes/CLAUDE_MEGATRON_TP_FC1_SWIGLU_SHARD_BUG_20260530.md` §一）：
同权重同输入下 loss 差 3.9e-4，`_prepare_input_embeds` / `_PlainQwen2Stack` / downcast /
`_speech_loss` 全部与 HF 对齐。**这条 parity 基线在移植后可以直接复用作验收标准。**

---

## 2. megatron-core 依赖面（MindSpeed 必须覆盖的范围）

`model.py` + `train.py` + `data/` 合计仅 13 处 megatron-core import：

```
megatron.core.models.gpt.gpt_model            GPTModel
megatron.core.models.gpt.gpt_layer_specs      get_gpt_layer_local_spec
megatron.core.models.common.embeddings.rotary_pos_embedding
megatron.core.transformer.transformer_block   TransformerBlock
megatron.core.transformer.transformer_config  TransformerConfig
megatron.core.transformer.transformer_layer
megatron.core.transformer.module              MegatronModule
megatron.core.tensor_parallel.layers          ColumnParallelLinear / RowParallelLinear
                                              / VocabParallelEmbedding
megatron.core.tensor_parallel.random
megatron.core.distributed                     + finalize_model_grads
megatron.core.parallel_state
megatron.core.utils                           init_method_normal
```

**全部是 megatron-core 标准公开接口，没有私有/边缘 API。** MindSpeed 的适配正是针对这些，
覆盖面上没有明显缺口。

### 2.1 结构上的有利点

代码分成两类，这个划分对移植非常有利：

| 部分 | 实现方式 | 移植含义 |
|---|---|---|
| 全局主干 36 层 | **megatron-core**（`GPTModel` / `ColumnParallelLinear` / `VocabParallelEmbedding`） | MindSpeed 的补丁目标，**自动覆盖** |
| local transformer + 8 个 head + embedding | **`_Plain*` 纯 torch 模块**（自写 RMSNorm / Attention / MLP） | 不走 Megatron 并行，`torch_npu` 直接可跑，**MindSpeed 不介入** |

`model.py` 注释说明了 `_Plain*` 的动机是「子模块名与 HF 完全一致，权重加载/导出是 1:1 改名，
不做 QKV 融合 / vocab padding / 分片合并」。这个为权重兼容做的选择，顺带让**语音生成侧完全
避开了 Megatron 并行机制**——而并行机制正是 MindSpeed 移植中最容易出问题的地方。

---

## 3. 风险清单

### 3.1 版本匹配（最大不确定性）

`Mimo-megatron` vendored **megatron-core 0.16.1**（`megatron/core/package_info.py`）。
MindSpeed 历来与特定 Megatron 版本强耦合，需确认：

- [ ] 当前 MindSpeed 支持哪些 megatron-core 版本？是否覆盖 0.16.1？
- [ ] 若不覆盖，是**降级 megatron**（会丢失下条的本地修复，需重新移植）还是**等/改 MindSpeed**？

> 这一条无法离线确认，需要在有网/有集群的环境查 MindSpeed 的支持矩阵。**建议作为第一件事。**

### 3.2 本地修复可能被 MindSpeed 补丁覆盖

`Mimo-megatron` 的 README 写明它是「vendored megatron-core 0.16.1 **+ TP/fc1 fixes**」。该修复的内容
（`Notes/CLAUDE_MEGATRON_TP_FC1_SWIGLU_SHARD_BUG_20260530.md`）：

> `linear_fc1`(SwiGLU gate|up) 的 TP 分片用 naive `chunk(dim=0)` 把 gate/up 切乱，
> **每个 global MLP 在 TP>1 全坏**。已修 + parity 验证（TP=2 forward loss 13.93 → 3.46）。

**风险**：MindSpeed 也会 patch tensor_parallel 相关实现。若它的补丁覆盖了这处本地修复，
**TP>1 会静默退化**——注意原症状是 loss 13.93 vs 3.46，量级很大但不会报错，只表现为训不动。

**必做的验收项**：移植后在 NPU 上重跑一次 TP=1 vs TP=2 的 forward parity
（脚本思路见该 Note §一 Step 4），确认 TP>1 没有退化。

### 3.3 `_Plain*` 模块的 NPU 算子

`_PlainAttention` 用 SDPA，`_PlainRMSNorm` 是手写 fp32 RMSNorm。需在 NPU 上验证：

- [ ] SDPA 在 torch_npu 上是否有等价实现、是否 fallback 到 CPU
- [ ] fp32 RMSNorm 的精度与性能
- [ ] 8 路 head 的 `CrossEntropyLoss` 在 NPU 上的表现

### 3.4 启动方式

团队 MindSpeed 作业用 **msrun**（MindSpore 启动器）而非 torchrun，PYTHONPATH 要挂
`msadapter` / `mindspeed` / `mindspeed_llm` / `megatron`（详见 ENV_SURVEY §3.6）。
`Mimo-megatron` 的 `steps/train_megatron.sh` 是 torchrun，需要改写。

注意 `steps/train_megatron.sh` 里有一处 **megatron 解析断言**（防止 PEP660 editable finder
把 import 路由到未修复的副本）——移植后这个断言的判据要跟着改，否则会误报。

---

## 4. 修正后的工作量估算

| 项 | ENV_SURVEY 原估 | 修正 | 依据 |
|---|---|---|---|
| LLM 主体 | 0.5 天 | **0** | `model.py` 已实现 |
| 语音生成侧（8 head + delay） | **1-2 周** | **0** | `model.py` 已实现且做过 HF parity |
| loss | 2-3 天 | **0** | `_text_loss` / `_speech_loss` 已实现 |
| 音频 tokenizer 进数据管线 | 3-5 天 | **0** | `local/*_data_prep.py` + `data/` 已实现 |
| 权重转换 | 3-5 天 | **0** | `loaders/` 双向转换已实现 |
| 推理 | 3-5 天 | **0** | `generate.py` + `local/synth_*.py` 已实现 |
| **MindSpeed 版本对齐 + 冲突排查** | — | **3-5 天**（版本不匹配则更久） | §3.1 / §3.2 |
| **NPU 算子验证（`_Plain*` + loss）** | — | **2-3 天** | §3.3 |
| **启动方式改造（torchrun → msrun）** | — | **1-2 天** | §3.4 |
| **TP parity 回归验证** | — | **1-2 天** | §3.2，必做 |
| **合计** | 2-4 周 | **1-2 周**（版本顺利的前提下） | |

**主要变化**：原估算把「写实现」当成主体（约 3 周），实际这部分已完成；剩下的是纯适配工作。

**最大变数仍是 §3.1 的版本匹配**——若 MindSpeed 不支持 megatron-core 0.16.1，需要降级
megatron 并重新移植 TP/fc1 修复，那时估算会退回 2-3 周。

---

## 5. 建议的执行顺序

1. **先在 CUDA 上跑通 baseline**（本机 8×H200）
   用现有 recipe 跑一个小规模训练，确认仓库开箱可用。**这一步不能跳**——移植后出问题，
   没有 baseline 就分不清是移植引入的还是本来就有。
   `model.py` 已验证可在 `/mnt/data1/swx/uv_env/mimo_audio`（py3.12 / torch 2.6.0+cu124）
   下 import 成功（仅 Apex 缺失警告，fallback 到 Torch Norm）。
2. **查 MindSpeed 支持矩阵**（§3.1）——决定后续路径，越早越好
3. 按 ENV_SURVEY §3 的团队 recipe 做适配（vendored 全家桶 + msrun + PYTHONPATH）
4. **NPU 上重跑 TP parity**（§3.2）——移植的验收红线
5. 小规模训练对齐 CUDA baseline 的 loss 曲线

---

## 附录：待确认事项

- [x] ~~`Mimo-megatron` 是否可直接修改~~ → **不要直接改**。remote 指向
      `/mnt/data2/dima/ControllableTTS/`（属主 dima），提交者全为 liuzhaoci，
      最近提交在数小时前，是活跃主线。移植会动 vendored megatron（可能降级 + 重新移植
      TP/fc1 修复），属破坏性改动，会搞坏他的 CUDA 主线。
      **本移植工作在 `MiMo-Audio-Training-RejectionDetection` 的 `mindspeed-port` 分支进行。**
      建议先与 liuzhaoci 沟通——他可能已有 NPU 计划，或知道 MindSpeed 的版本情况
      （正是 §3.1 最大的不确定项）
- [ ] MindSpeed 当前支持的 megatron-core 版本范围
- [ ] 昇腾集群上是否已有可用的 MindSpeed 环境（ENV_SURVEY §1.1 提到现役
      `PyTorch-2.1.0/py3.9` 就是服务 MindSpeed 的）
- [ ] `path_common.sh` 里的环境指针（`MIMO_MEGA_PY` / `MIMO_MODEL` 等）全为空，
      需要按本机/集群实际路径填 `path_common.local.sh`
