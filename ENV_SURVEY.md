# 训练环境调研报告

> 调研日期：2026-08-14。写给接手的 agent。
>
> **本报告以训练启动脚本的目标环境（ModelArts 昇腾 NPU 作业）为准。** 当前开发容器是纯 CPU 机器，只用来写代码、下载模型，**后续不会用它跑任何训练**——关于它只在附录里记一条下载相关的备忘。
>
> 另：本次调研了 `/home/ma-user/work/algorithm/Qwen35_huanyu_9B_whj/`（团队把模型改上 MindSpeed 的现成案例），改造模式见 §3。

---

## 0. 结论速览

| 问题 | 答案 |
|---|---|
| 训练在哪跑？ | ModelArts **昇腾 D910b** 训练作业，多机多卡；团队全部算力脚本都是昇腾（388 个），无任何 GPU 使用痕迹 |
| 启动脚本按什么约定写的？ | `mimo_audio_train/scripts/run_v2_cot_tts_npu.sh`，照搬集群脚本惯例（`MA_VJ_NAME` 分支 / `VC_WORKER_HOSTS` / torchrun + nccl→hccl / 环境变量全覆盖），见 §2 |
| 现役集群环境能用吗？ | **不能直接用**。现役 conda 是 `PyTorch-2.1.0/py3.9`（服务 MindSpeed），本仓库 HF 代码要求 Python ≥3.10（PEP 604 注解），需要新建 conda 环境 |
| 昇腾上必须用 MindSpeed 吗？ | 不是。HF + torch_npu 可以直接跑（本仓库已配好 NPU 适配） |
| 团队是怎么改上 MindSpeed 的？ | 有一套成熟 recipe：vendored 全家桶 + 写 layer_spec + JSON 组装多模态 + convert_ckpt 插件转权重 + msrun 启动，详见 §3 |
| 移植 MiMo-Audio 到 MindSpeed 要多久？ | 2-4 周。LLM 主体便宜，语音生成侧（8 路 RVQ head + delay pattern）没有现成先例 |
| 模型/数据在哪？ | 模型已下载校验：本机 SFS `dataset/wsj-mimo-data/Mimo-audio-ckpt/`（7B-Instruct 15GB + Tokenizer 3.7GB），需同步到集群；数据 jsonl/wav 在集群 `/opt/huawei/dataset/duplex_whj_data/` |

---

## 1. 目标环境：ModelArts 昇腾训练作业

- 昇腾 **D910b** NPU；CANN 挂载 `/usr/local/Ascend`（`${CANN_DIR}`），启动先 `source ${CANN_DIR}/ascend-toolkit/set_env.sh`（MindSpeed 作业还会 source `nnal/atb/set_env.sh`，HF 路线不需要）
- 作业环境变量（团队脚本通用）：`MA_VJ_NAME`（存在=训练作业，不存在=DevContainer 调试）、`MA_NUM_GPUS`、`MA_NUM_HOSTS`、`VC_TASK_INDEX`（本机 rank）、`VC_WORKER_HOSTS`（取第一项即 master 地址）
- 路径约定：作业内 work_root=`/opt/huawei`；数据根 `/opt/huawei/dataset/duplex_whj_data/`；模型/输出 `/opt/huawei/quoteModel/...`；团队还从 `/opt/huawei/dataset/sfs_al/pkg/` 装私有 wheel
- 后端统一写 **nccl**（torch_npu 自动映射到 hccl）；配 `HCCL_CONNECT_TIMEOUT=3600` / `HCCL_EXEC_TIMEOUT=7200`（checkpoint save 会卡，Exec 超时要给大）
- 常用环境变量：`CUDA_DEVICE_MAX_CONNECTIONS=1`、`COMBINED_ENABLE=1`、`CPU_AFFINITY_CONF`、`NPU_ASD_ENABLE=0`、`ASCEND_SLOG_PRINT_TO_STDOUT=0`、`ASCEND_GLOBAL_LOG_LEVEL=3`、`PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`、`TOKENIZERS_PARALLELISM=1`、`OMP_NUM_THREADS=1`
- 日志惯例：`| tee` 到 LOGDIR 后 `chmod 440`

### 1.1 现役环境与缺口

| 环境 | 用途 | 与本仓库的关系 |
|---|---|---|
| `PyTorch-2.1.0` / **py3.9**（现役） | MindSpeed 训练/推理（pretrain_al_cls.sh 里路径写死） | **不可用**：仓库代码 `X \| None` 注解（PEP 604），py3.9 import 即 TypeError；transformers 也需 ≥4.41 |
| 待建新环境 | HF 路线跑本仓库 | 需要：py3.10+、torch_npu（与 CANN 配套 wheel）、`pip install -r requirements.txt`（transformers 4.49.0）、torchaudio/librosa/soundfile/peft |

**HF 路线唯一的硬门槛就是新建这个环境**；MindSpeed 路线则沿用现役 PyTorch-2.1.0 环境，无需新环境。

### 1.2 GPU 配额

团队代码里看不到任何 GPU 使用证据；ModelArts 是否提供 GPU flavor 未确认（只能去控制台看）。**当前默认按昇腾规划。**

---

## 2. 启动脚本 run_v2_cot_tts_npu.sh（本 commit 新增）

`mimo_audio_train/scripts/run_v2_cot_tts_npu.sh`，按 §1 的作业约定编写，要点：

- `MA_VJ_NAME` 分支：训练作业 → work_root=`/opt/huawei`、卡数 `$MA_NUM_GPUS`、`$MA_NUM_HOSTS`、rank `$VC_TASK_INDEX`、master 优先取 `VC_WORKER_HOSTS` 第一项；DevContainer 调试 → localhost 单机
- 设备可见性交给 ModelArts 调度，**不设** `ASCEND_RT_VISIBLE_DEVICES`（仓库里 train_multiGPU_torchrun.sh 是裸机逻辑，不要在作业环境里用）
- 全部路径/超参可用环境变量覆盖（`MODEL_PATH` / `SPEECH_TOKENIZER_PATH` / `DATA_PATH` / `VALID_PATH` / `OUTPUT_DIR` / `CONDA_ENV` 等）——目标环境 conda 可能不同，留空 `CONDA_ENV` 即用镜像默认 python
- 默认 FSDP FULL_SHARD（7B 全参 ≈112GB，单卡放不下）；卡少 `FSDP_OFFLOAD=True`；`LORA=True SHARD=False` 回退
- 内置预检：import torch_npu、transformers ≥4.41、四个路径存在；`--fsdp "full_shard auto_wrap"` 必须作为单个带引号字符串传（HfArgumentParser 单值参数）
- `NUM_WORKERS=0`：AudioDataSet 的 `__getitem__` 在设备上跑 tokenizer encoder，DataLoader fork 子进程再初始化设备会 RuntimeError
- 用 torchrun（HF/accelerate 标准，与 MindSpeed 作业的 msrun 是两套体系，不要混）

---

## 3. 团队怎么改成 MindSpeed 的（Qwen35_huanyu_9B_whj 调研）

该仓库是「Qwen3.5-9B + HuanyuEnc 音频编码器 + 分类头」的拒识检测模型（duplex_huanyu_qwen35），是团队 HF→MindSpeed 改造的完整案例。模式如下：

### 3.1 仓库结构：vendored 全家桶

仓库根目录直接内嵌整个 MindSpeed 栈：`mindspeed/`、`mindspeed_llm/`、`mindspeed_mm/`、`msadapter/`、`megatron/`（另有 `transformers/`、`diffusers/`）。训练入口是根目录的**手写薄脚本**（`pretrain_gpt.py`、`pretrain_qwen2vl.py`、`pretrain_al_cls.py`、`infer_cls.py` 等），每个只实现 megatron 要求的几个钩子：

```
model_provider / forward_step / loss_func / train_valid_test_datasets_provider / extra_args_provider
```

（`pretrain_al_cls.py` 里 grep 到的结构，CLS 任务只训分类头，其余冻结。）

### 3.2 新架构 = 写一个 layer_spec

`mindspeed_llm/tasks/models/spec/` 下每类模型一个 spec 文件（qwen3_5_spec.py、minicpm_spec.py、hunyuan_spec.py、mtp_spec.py……）。Qwen3.5 的混合注意力（`--layer-type-list l,l,l,f` 的 gated linear attention）是团队自己写的模块：`mindspeed_llm/tasks/models/transformer/gated_attention.py`、`gated_delta_network.py` 等，spec 里用 `ModuleSpec` 组装。**加一个新模型 = 新 spec + 可能的新 transformer 子模块**，再在启动脚本里 `--spec mindspeed_llm.tasks.models.spec.xxx layer_spec` 引用。

### 3.3 多模态 = JSON 组装

`examples/mm_model/duplex_huanyu_qwen35/qwen35_9B_cls.json` 把三个部件拼起来：

- `audio_encoder`（huanyuenc，vggconformer 配置直接序列化成字符串）+ `audio_projector`（linear，down_sample 2）
- `text_decoder`（qwen3_5_lm，完整的 megatron 风格参数：num_layers 32 / hidden 4096 / PP=2 按 12,20 切 / yarn rope / vocab 248320）
- 特殊 token（`audio_context_token_id` 等）在 JSON 里声明

配套还有 `--mm-data` / `--mm-tool` 两个 JSON（音频数据集描述 + 工具配置），由 `mindspeed_mm` 消费。

### 3.4 权重转换 = convert_ckpt.py 插件体系

- 根目录 `convert_ckpt.py`：通用转换工具，loader/saver 以插件加载（`mindspeed_llm/tasks/checkpoint/loader_hf.py`、`loader_mg.py`、`loader_optim.py`、`saver.py`、`optim_converter.py`）
- 转换产物是 megatron 格式的 `iter_XXXXXX` 目录（如 `qwen9b_12_20_mg/iter_0000001`，`mg`=megatron 转换版），训练时 `--load` 加载
- **音频编码器权重不放进 iter 目录**：单独存 `.pt` 文件（`--huanyuenc-path .../checkpoint_enc_only.pt`），由任务代码自行加载——`convert_weight_al/` 目录（含 `convert_param.py`）就是干这个的
- 根目录另有 `merge_pt.py`、`save_random_weight.py`、`print_md5.py` 等配套工具

### 3.5 tokenizer 不转换

`--tokenizer-type PretrainedFromHF --tokenizer-name-or-path /opt/huawei/quoteModel/duplex_whj_exp/Qwen3.5-9B`——直接指 HF 目录，megatron 侧兼容加载，**无需转 .model 格式**。

### 3.6 启动 = msrun + MindSpore 适配层

- 启动器是 **msrun**（MindSpore 的，不是 torchrun）：`--local_worker_num/--worker_num/--node_rank/--master_addr/--master_port/--log_dir/--join`
- 作业里现场装依赖：`pip install mindspore`（`${MS_WHL}`）、triton_ascend wheel、替换 triton 两个文件、`export TRITON_BACKEND=mindspore`
- PYTHONPATH 挂 `msadapter/msa_thirdparty` + `mindspeed-llm` + `msadapter` + `mindspeed` + `megatron`
- 训练入口 `msrun ... pretrain_al_cls.py --distributed-backend nccl --use-mcore-models ...`

### 3.7 部分冻结训练先例

`--freeze-llm --freeze-audio-encoder`，只训新增的 CLS head——与本仓库 V2「冻结主干、只训新增语音生成部件」的场景结构相似，说明 MindSpeed 侧支持这种玩法。

### 3.8 数据管线

`train.config`（yaml）→ `mindspeed_mm/tools/al_tools/read_data_len.py` 读出 TRAIN_ITERS/SEQ_LEN/GBS/数据路径；文本数据 `preprocess_data.py` 转 megatron 二进制；音频数据用 mm-data JSON 描述。

---

## 4. 把 MiMo-Audio 按这套 recipe 移植 = 逐项工作量

| 项 | 团队先例 | MiMo-Audio 的活 | 估时 |
|---|---|---|---|
| LLM 主体（Qwen2-7B dense） | 标准 dense spec 现成（qwen3_5/mtp 等可参考） | 基本照抄，零新模块 | 0.5 天 |
| 语音生成侧 | **无先例**。huanyu 线是编码器+分类头，不是生成式 | 新增：input_local_transformer、speech_group_downcast、**8 个 lm_head + delay pattern（group_size=4、音频码在 ::4 位置）**，全部要写成 megatron 模块 | 1-2 周 |
| loss | loss_func 钩子现成（pretrain_al_cls.py 可抄） | 8 通道加权 + speech_mask 的 loss_func 自定义 | 2-3 天 |
| 音频 tokenizer | 文本 tokenizer 用 PretrainedFromHF 直连 | MiMo-Audio-Tokenizer 要进数据管线：wav → mel → 8 路码本 → 按 group_size 打组进 input_ids | 3-5 天 |
| 权重转换 | convert_ckpt.py 插件 + 编码器 .pt 分离先例（convert_weight_al/） | 写 MiMo 的 loader/saver 插件：HF safetensors → 各 part 命名映射（8 个 lm_head 无模板） | 3-5 天 |
| 数据 | mm-data JSON 模板（audio_data_pretrain.json） | prepare_v2_data.py 产物 → mm-data 描述 | 1-2 天 |
| 推理 | infer_cls.py 模板 | 生成 8 路码本 → 还原 delay → 音频解码（tokenizer 解码器侧） | 3-5 天 |
| **合计** | | | **2-4 周** |

结论不变：**不是小改**。LLM 部分几乎免费，语音生成侧是全新工作，且团队现有代码里没有任何「多码本生成式语音 head」的先例可抄。

---

## 5. 两条路线对比

| | A. HF + torch_npu（推荐起步） | B. 移植 MindSpeed |
|---|---|---|
| 环境 | **需要新建 conda**（py3.10+ torch_npu，§1.1） | 沿用现役 PyTorch-2.1.0/py3.9 |
| 代码 | 已完成：仓库自带 NPU 适配 + run_v2_cot_tts_npu.sh | §4 全套，2-4 周 |
| 性能 | FSDP 在 torch_npu 上可能有坑、速度低于 MindSpeed | 团队调优过的稳定栈 |
| 风险 | 首跑调试 1-3 天 | 语音生成侧无先例，架构必须逐个自研 |

建议：先 A 验证 V2 方案（CoT 文本能否引导出可控 TTS、数据/loss 是否正确），验证有效再评估 B。若团队硬性要求上 MindSpeed，§3 的 recipe 就是施工图。

**背景备注**：团队 MindSpeed 上的 duplex_huanyu_qwen35 本身就是「拒识检测」模型（Qwen3.5-9B + huanyu 音频编码器 + 2 分类头）。本仓库 V2（MiMo-Audio CoT 控制 TTS）的定位是给拒识检测**合成成对的接受/拒识数据**，两条线是互补关系，不是互相替代。

---

## 6. 对 V2_README.md 与仓库代码的核对结论（摘要）

V2_README.md 逐条核对过代码，**基本属实**（上游 append bug 修复、labels_with_loss_segments 使 CoT 可训练、loss 加权机制、fsdp_use_orig_params 必要性、prepare_v2_data.py 各项声明、内容顺序 [text, audio]）。已知偏差：

1. **V2_README 声称 generate.py:12 被 NPU 迁移覆盖——错误**。`generate.py` 独立运行、不 import `train.py`，`transfer_to_npu` 不会执行；第 12 行硬编码 `device = "cuda"`，NPU 上会崩。
2. 行号漂移：README 写 train.py:36 的 NPU 块，实际 14-19 行；`torch.cuda.device_count()` 在 38 行。
3. `train_multiGPU_torchrun.sh` 不适合作业环境（裸机逻辑：自设 `ASCEND_RT_VISIBLE_DEVICES` + hccl + localhost），且从仓库根跑找不到 train.py、从子目录跑 import 不到包。集群一律用 run_v2_cot_tts_npu.sh。
4. 潜在坑（未实测）：train.py:38 单卡时强制 `mp.set_start_method("spawn")`，而 dataset 持有 7B 模型对象，spawn 下 pickle 可能爆内存。建议多卡跑或删掉该分支。

---

## 7. 待办清单

- [ ] **建集群 HF 环境**（路线 A 的第一件事）：py3.10+、torch_npu（与 CANN 配套）、`pip install -r requirements.txt`、torchaudio/librosa/soundfile/peft
- [ ] **同步模型到集群 SFS**：`Mimo-audio-ckpt` 两个目录 → `/opt/huawei/...`（作业里可用 MODEL_PATH/SPEECH_TOKENIZER_PATH 覆盖指向）
- [ ] **集群备数据**：prepare_v2_data.py 在集群跑（源 jsonl 在 `/opt/huawei/dataset/duplex_whj_data/`；sibling 仓库 MiMo-Audio-RejectionDetection 的 data_report.md 有数据集清单：CC_new_0601_0630 99,231 / CC_new_0701_0730 120,462 / car_all_0415_0424 277,087，16kHz mono）
- [ ] 修 V2_README 的 generate.py:12 声明 + train.py 行号（一行改动）
- [ ] 单卡 NPU 时 spawn/pickle 坑的验证（§6.4）
- [ ] 若走路线 B：按 §3 recipe 施工，先做 §4 表格里 LLM 主体 + loss 两项验证可行
- [ ] 确认 ModelArts 是否有 GPU flavor（路线 C 前提，低优先级）

---

## 附录 A. 开发容器备忘（仅下载用，不跑训练）

- 纯 CPU、Python 3.9（conda `base` / `python_3_9`），**不要**用它 import 仓库代码或备数据（PEP 604 直接崩）
- 网络走代理 `proxy-notebook.modelarts.com:8083`：**curl 可用（~40MB/s），python-requests 稳定 503，huggingface_hub 库不可用**；hf-mirror.com 不通
- 下载 HF 模型用 `/home/ma-user/work/dataset/wsj-mimo-data/Mimo-audio-ckpt/hf_download.sh`（纯 curl，断点续传）：
  ```bash
  bash hf_download.sh <repo_id> <local_dir>
  ```
- 已下载并校验：`MiMo-Audio-7B-Instruct`（15GB，4 分片，model_type=qwen2）、`MiMo-Audio-Tokenizer`（3.7GB，1305 tensors），目录同 `hf_download.sh`
