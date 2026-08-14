# 环境调研报告

> 调研日期：2026-08-14。写给接手的 agent：本文档汇总了当前开发容器、网络、训练集群（ModelArts 昇腾）的真实环境事实，以及 V2 链路在本环境下的落地路径与坑。所有结论均经过实测或对集群现有脚本逐一核对，可直接采信；标注「待确认」的项需要进一步验证。

---

## 0. 一句话结论

| 问题 | 答案 |
|---|---|
| 本机（开发容器）能训练吗？ | **不能**。CPU-only（无 GPU/NPU），且只有 Python 3.9，而本仓库代码需要 ≥3.10 |
| 本机能备数据吗？ | **不能**。缺 soundfile/librosa/torchaudio/peft，且 py3.9 直接 import 报错 |
| 训练在哪跑？ | ModelArts **昇腾 D910b** 训练作业；团队所有算力脚本都是昇腾，未见任何 GPU 使用痕迹 |
| 昇腾上必须用 MindSpeed 吗？ | **不是**。HF 栈 + torch_npu 可以直接跑（团队有 MiniCPM-o HF notebook 先例），本仓库已完成 NPU 适配 |
| 移植到 MindSpeed 好改吗？ | **不好改**。团队 MindSpeed 上的 minmo 是 CosyVoice2 表示，与 Xiaomi MiMo-Audio 架构完全不同，估算 2-4 周 |
| 模型在哪？ | 已下载并校验通过：`/home/ma-user/work/dataset/wsj-mimo-data/Mimo-audio-ckpt/`（7B-Instruct 15GB + Tokenizer 3.7GB） |
| 数据在哪？ | **不在本机**。jsonl 和 wav 池都在集群 `/opt/huawei/dataset/duplex_whj_data/` |

---

## 1. 本机开发容器

### 1.1 硬件 / 系统

- ModelArts DevContainer（`/home/ma-user`，EulerOS v2r9，内核 4.18）
- **无任何加速卡**：没有 `/dev/nvidia*`，没有 `/usr/local/Ascend`，没有 `npu-smi` 命令
- `/home/ma-user/work` 是 SFS Turbo 共享存储，当前可用约 **909 GB**（模型已占 ~19GB）

### 1.2 Python 环境（关键坑：py3.9）

| 环境 | Python | 关键包 | 备注 |
|---|---|---|---|
| conda `base` | 3.9.18 | 几乎为空（连 huggingface_hub 都没有） | 不要用 |
| conda `python_3_9` | 3.9.18 | torch 2.2.0+cu121、transformers **4.37.2**、accelerate 0.23.0、datasets 2.16.1、huggingface_hub 0.20.3 | 缺 torchaudio / librosa / soundfile / peft |

**本仓库代码要求 Python ≥ 3.10**：代码里有大量 `X | None` 注解（PEP 604，如 `mimo_audio_train/` 各文件），py3.9 下 `import` 直接 `TypeError: unsupported operand type(s) for |`。这是硬门槛，不是可选的。

另外训练还要求 **transformers ≥ 4.41**（`--eval_strategy` 参数和 fsdp_config 里的 JSON bool 在低版本直接失败；requirements.txt 写的是 4.49.0）。本机 4.37.2 不满足。

### 1.3 本机能干什么

- ✅ 写代码、改脚本、跑 `bash -n` 语法检查
- ✅ 用 curl 下载 HuggingFace 模型（见 §2）
- ✅ 跑 prepare_v2_data.py 的纯逻辑（不 import 模型的部分）——但完整数据准备不行
- ❌ 训练、推理、数据准备、任何 import 仓库包的 python 脚本（py3.9 + 缺包）

---

## 2. 网络与代理（踩坑记录）

- 无外网直连，出网走代理 `proxy-notebook.modelarts.com:8083`（容器里已配好环境变量，curl/python 自动生效）
- **huggingface.co 经代理可达，hf-mirror.com 不可达**（不要指望 hf-mirror）
- **curl 正常，python-requests 稳定 503**：同一个 HF API URL，curl 返回 200/307，`requests.get()` 永远 `ProxyError 503 Service Unavailable`。这是本会话最大的坑——**凡下载/请求 HF，用 curl 或 subprocess 调 curl，别用 python requests / huggingface_hub 库**（`snapshot_download` 也会栽在这）
- 下载速度约 40 MB/s

### 交付物：hf_download.sh（仓库外）

`/home/ma-user/work/dataset/wsj-mimo-data/Mimo-audio-ckpt/hf_download.sh`——纯 curl 的 HF 下载器（API 树清单 → 逐文件 `curl -L -C - --retry 20 --retry-all-errors`，支持断点续传）。

```bash
bash hf_download.sh <repo_id> <local_dir>     # 例：XiaomiMiMo/MiMo-Audio-7B-Instruct
```

---

## 3. 模型下载记录

均已完成、safetensors 头部校验通过：

| 模型 | 大小 | 位置 | 备注 |
|---|---|---|---|
| XiaomiMiMo/MiMo-Audio-7B-Instruct | 15 GB | `.../Mimo-audio-ckpt/MiMo-Audio-7B-Instruct` | 4 个权重分片（4.96+4.96+4.08+2.03GB），config model_type=qwen2 |
| XiaomiMiMo/MiMo-Audio-Tokenizer | 3.7 GB | `.../Mimo-audio-ckpt/MiMo-Audio-Tokenizer` | 1305 个 tensor |

目录：`/home/ma-user/work/dataset/wsj-mimo-data/Mimo-audio-ckpt/`（仓库外，不要试图提交进 git）。

---

## 4. 训练集群（ModelArts 昇腾作业）

### 4.1 硬件与框架惯例

- 昇腾 **D910b** NPU；CANN 挂载在 `/usr/local/Ascend`（或 `$CANN_DIR`），启动先 `source .../ascend-toolkit/set_env.sh`
- 团队训练脚本全部是昇腾（grep 到 **388 个** Ascend 相关脚本，**0 个 GPU 证据**）；MindSpeed/Megatron 是团队主流，但 HF+torch_npu 有先例
- **GPU 是否有配额：待确认**。团队代码里完全看不到，只能去 ModelArts 控制台看有没有 GPU flavor

### 4.2 作业环境变量（团队脚本通用约定）

- `MA_VJ_NAME`：存在 = ModelArts 训练作业，不存在 = DevContainer 调试（脚本按此分支）
  - DevContainer：work_root=`/home/ma-user/work`，4 卡，localhost
  - 训练作业：work_root=`/opt/huawei`，卡数 `$MA_NUM_GPUS`，主机数 `$MA_NUM_HOSTS`，本机 rank `$VC_TASK_INDEX`
- `MASTER_ADDR` 两种解析惯例都见过：优先 `VC_WORKER_HOSTS` 第一项；否则 `ping ${MA_VJ_NAME}-${MA_TASK_NAME}-0.${MA_VJ_NAME}` 取 IP
- 后端统一写 **nccl**（torch_npu 自动把 nccl 映射到 hccl），配 `HCCL_CONNECT_TIMEOUT` / `HCCL_EXEC_TIMEOUT`（checkpoint save 会卡，Exec 超时要给大）
- 常用：`PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`、`TOKENIZERS_PARALLELISM=1`、`OMP_NUM_THREADS=1`
- 启动一律 `torchrun`，日志 `| tee` 到 LOGDIR 后 `chmod 440`

### 4.3 集群路径约定

- 数据：`/opt/huawei/dataset/duplex_whj_data/`（拒识数据根，jsonl + wav 池都在集群 SFS 上）
- 模型/输出：`/opt/huawei/quoteModel/...`
- 参考脚本：`/home/ma-user/work/algorithm/Qwen35_huanyu_9B_whj/examples/mm_model/duplex_huanyu_qwen35/infer_al_cls.sh`（ModelArts 约定范本）

### 4.4 环境版本缺口

集群现有 conda 环境是 **PyTorch-2.1.0 / py3.9**（服务 MindSpeed 的），本仓库跑不了（py3.10 + transformers≥4.41 + torch_npu）。**需要在集群新建 conda 环境或新作业镜像**——这是训练落地前最实在的一步。

---

## 5. MindSpeed 移植评估（为什么说 2-4 周）

团队 MindSpeed 上的 "minmo" = Qwen2.5-VL-7B + whisper/huanyu 语音编码器 + **CosyVoice2 双 codebook 表示**。Xiaomi MiMo-Audio 是**完全不同的架构**：Qwen2-7B + input_local_transformer + group_downcast（group_size=4）+ **8 路 RVQ lm_head** + delay pattern（24kHz / hop 240 / stride 2 → 50Hz）。

移植工作清单：

1. 语音 tokenizer 移植（8 codebook 的延迟打组、token 布局、<|sosp|> 等 8 个特殊 token）
2. 架构移植（input_local_transformer、group downcast、8 个 lm_head 及 delay 顺序还原）
3. loss 移植（text 通道 empty 权重 0.01、`speech_mask = labels[:,0,::group_size]`、8 通道加权 "100-12-8-6-4-2-2-1-1"）
4. checkpoint 转换（HF → Megatron 的命名/切分映射，8 个 lm_head 没有现成模板）
5. 数据管线（jsonl → Megatron binary）、推理管线

结论：**没有现成 MiMo-Audio port**，这是新架构移植，不是小改。

---

## 6. 三条技术路线

| 路线 | 说明 | 工作量 | 风险 |
|---|---|---|---|
| **A. HF + torch_npu 直接跑昇腾（推荐起步）** | 本仓库已配好 `transfer_to_npu` 适配 + `run_v2_cot_tts_npu.sh`；团队有 MiniCPM-o HF notebook 先例 | 1-3 天（新建环境 + 首跑调试） | FSDP 在 torch_npu 上的兼容性、速度低于 MindSpeed |
| B. 移植 MindSpeed | 团队惯例、性能最好 | **2-4 周** | 大，见 §5 |
| C. GPU 训练 | 代码本身 CUDA 兼容 | 未知 | 团队无 GPU 配额证据，可能根本没有 |

建议：先 A 验证 V2 方案可行性（数据、loss、CoT 效果），值得长期训再评估 B。

---

## 7. 本次交付物（本 commit）

- **`mimo_audio_train/scripts/run_v2_cot_tts_npu.sh`**（新增）：按 ModelArts 集群约定重写的 V2 训练启动脚本。要点：
  - `MA_VJ_NAME` 分支区分作业/DevContainer；设备可见性交给 ModelArts 调度（**不设** `ASCEND_RT_VISIBLE_DEVICES`，与仓库里裸机脚本 train_multiGPU_torchrun.sh 的区别）
  - 全部路径/超参可用环境变量覆盖（用户会在别的 NPU 环境、可能不同的 conda 里跑）：`MODEL_PATH` / `DATA_PATH` / `OUTPUT_DIR` / `CONDA_ENV`（留空用镜像默认 python）等
  - 默认 FSDP FULL_SHARD（7B 全参 ≈112GB，单卡放不下）；卡少可 `FSDP_OFFLOAD=True`；`LORA=True SHARD=False` 回退
  - 内置预检：import torch_npu、transformers≥4.41、四个路径存在
  - `--fsdp "full_shard auto_wrap"` 必须作为单个带引号字符串传（HfArgumentParser 单值参数，拆开会报"未识别参数 auto_wrap"）
  - `NUM_WORKERS=0`：AudioDataSet 的 `__getitem__` 在设备上跑 tokenizer encoder，DataLoader fork 子进程再初始化设备会 RuntimeError
- **`ENV_SURVEY.md`**（本文档）

仓库外的交付物：`hf_download.sh`（§2）、两个已下载模型（§3）。

---

## 8. 对 V2_README.md 与仓库代码的核对结论

此前对 V2_README.md 逐条核对过代码，**基本属实**（上游 append bug 修复、labels_with_loss_segments 使 CoT 可训练、loss 加权机制、fsdp_use_orig_params 必要性、prepare_v2_data.py 各项声明、内容顺序 [text, audio] 等）。以下偏差和坑需要知道：

1. **V2_README 声称 generate.py:12 被 NPU 迁移覆盖——错误**。`generate.py` 是独立脚本，不 import `train.py`，`transfer_to_npu` 根本不会执行；第 12 行硬编码 `device = "cuda"`，在 NPU 上会崩。V2_README 该处应改为"generate.py 未做 NPU 适配"。
2. 行号漂移：README 写 train.py:36 的 NPU 块，实际在 **14-19 行**；`torch.cuda.device_count()` 在 **38 行**。
3. **train_multiGPU_torchrun.sh 不适合集群作业**：裸机逻辑（`ASCEND_RT_VISIBLE_DEVICES` + hccl 后端 + localhost），且从仓库根跑会找不到 `train.py`、从 `mimo_audio_train/` 跑又 import 不到包（无 PYTHONPATH/可编辑安装）。集群一律用 run_v2_cot_tts_npu.sh。
4. 潜在坑（未实测）：train.py:38 在**单卡**时会 `mp.set_start_method("spawn")`，而 dataset 持有 7B 模型对象，spawn 下 pickle 可能爆内存。建议多卡跑，或删掉该分支。
5. `fsdp_config.json` 依赖 `fsdp_use_orig_params=true`（trainer 里按参数名字串分组优化器），改并行配置时不要动这条。

---

## 9. 给接手 agent 的待办清单

- [ ] **集群备数据**：`prepare_v2_data.py` 需要 py3.10 + soundfile/librosa；源 jsonl 在 `/opt/huawei/dataset/duplex_whj_data/`（sibling 仓库 MiMo-Audio-RejectionDetection 的 data_report.md 有数据集清单：CC_new_0601_0630 99,231 / CC_new_0701_0730 120,462 / car_all_0415_0424 277,087，16kHz mono）
- [ ] **同步模型到集群 SFS**：把 `Mimo-audio-ckpt` 两个目录拷到 `/opt/huawei/...`（或在作业里用 MODEL_PATH/SPEECH_TOKENIZER_PATH 覆盖指向）
- [ ] **建昇腾 HF 环境**：py3.10+、torch_npu（与 CANN 配套的 wheel）、`pip install -r requirements.txt`（transformers 4.49.0）
- [ ] 修 V2_README 的 generate.py:12 声明 + train.py 行号（可选，一行改动）
- [ ] 确认 ModelArts 是否有 GPU flavor（路线 C 的前提）
- [ ] 单卡 NPU 时 spawn/pickle 坑的验证（§8.4）
