# V2 实验：CoT 控制的 TTS —— 代码说明

> 面向后续接手者（含 AI agent）。本文说明这些改动**为什么**这么写，尤其是几处
> 反直觉的地方——不了解背景很容易「顺手改回去」，那会静默破坏实验。

---

## 1. V2 要做什么

训一个**由 CoT 控制的单轮 TTS**：

- **输入**：当前句文本（**不给参考音频**）
- **输出**：先生成 CoT，再生成该句音频
- **验证目标**：同一句文本，只换 CoT，腔调跟着变

产物是一个能批量造拒识训练数据的合成器——同一句文本合出「对机版 / 对人版」，
**打破文本与标签的相关性**（真实数据里「导航去 XX」几乎必然 accept，模型能靠文本
作弊；合成数据能提供反事实样本）。

### CoT 格式

```
[证据] {gemini 的 evidence 逐条以"；"连接}。
[理由] {gemini 的 reason}
[拒识结果] 拒识 | 识别
```

只用 gemini 打标的 `reason` + `evidence` 两个字段，**不引入任何外部信息**
（不算语速/停顿/音量——gemini 没有这些信息，硬填等于编造，会让 CoT 变噪声）。

### 三条刻意的设计约束（不要「优化」掉）

| 约束 | 原因 |
|---|---|
| **不给 ref 音频** | ref 一给，「腔调来自 ref」和「腔调来自 CoT」就分不开，实验失去意义。副作用是输出音色不可控（会坍缩到默认嗓音），这是接受的代价 |
| **音频预处理只做 VAD** | 产品决策。不加语速、电平等任何其它过滤 |
| **不做类别平衡** | 产品决策，全量使用 |

另外：只保留 **gemini 打标与真值一致**的样本（不一致的丢弃，约 11%）。
因为 CoT 是围绕 gemini 自己的判断写的，若用真值覆盖标签，会出现「证据说该拒、
结论说接受」的自相矛盾样本——这对「验证 CoT 能否控制生成」是直接的毒。

---

## 2. 改了上游哪些文件（重要）

本仓库 fork 自官方 MiMo-Audio-Training，以下是相对 `Initial commit` 的改动。

### 2.1 `dataset/speech_dataset.py` —— 修官方 bug（不修则完全跑不起来）

原代码：

```python
input_segments.append(
    InputSegment(text=item['Chain-of-thought'], ...),   # 参数 1
    InputSegment(text="</think>\n", ...)                # 参数 2
)
```

`list.append()` 只接受一个参数 → `TypeError`，`thinking=True` 分支必崩。

而 `thinking` 的另外两个分支**根本不读 `Chain-of-thought`**：
- `False` → 只插一个空的 `<think>\n\n</think>\n`
- `None` → 什么都不插

**也就是说官方这套 toolkit 的 CoT 训练路径从未被跑通过。** 已拆成两次 `append`。

> **推论**：后面很可能还有别的未跑通路径。**100 条 overfit 自检不能省** ——
> 它是唯一能把整条链路趟通的手段。

### 2.2 `train.py` —— 昇腾 NPU 适配

顶部加了自动迁移：

```python
try:
    import torch_npu
    from torch_npu.contrib import transfer_to_npu   # torch.cuda.* → torch.npu.*
    IS_NPU = True
except Exception:      # 不能用 ImportError：CANN 不全时会抛 OSError/RuntimeError
    IS_NPU = False
```

位于 `train.py:14-19`。它覆盖了**同一进程内**后续所有硬编码 CUDA 调用——
`train.py:38` 的 `torch.cuda.device_count()`、`utils.py` 的 `torch.cuda.synchronize()`、
`models/mimo_audio.py:45` 的 `torch.cuda.is_available()`。
没装 `torch_npu` 时自动跳过，CUDA 环境行为不变。

**位置不能挪**：必须在 `import transformers` 和 `torch.cuda.device_count()` 之前。

⚠️ **`generate.py` 不在覆盖范围内**——它是独立入口，不 import `train.py`，
所以那边的 `transfer_to_npu` 根本不会执行。已在 `generate.py` 顶部**单独加了一份
相同的 shim**，并把硬编码的 `device = "cuda"` 改成按可用性探测。
以后再新增独立入口脚本，记得照做。

### 2.3 `utils.py` —— FSDP 保存路径

`safe_save_model_for_hf_trainer` 原本只处理 DeepSpeed，FSDP 下会走到裸
`trainer.model.state_dict()`，拿到的可能是分片权重，且 `_save` 落到 `torch.save`
分支时**不写 config.json**，导致 `from_pretrained` 加载不了。已增加：

```python
if getattr(trainer, "is_fsdp_enabled", False):
    trainer.save_model(output_dir)   # 唯一 FSDP 感知的保存路径
    return
```

---

## 3. 新增文件

### 3.1 `scripts/prepare_v2_data.py` —— 数据准备

```
读 jsonl → uttid 去重 → gemini/真值一致性筛选 → 定位 wav
  → VAD 切首尾静音 → CoT 转写 → 输出 train.json / validate.json
```

**用法**

```bash
python prepare_v2_data.py \
    --dataset cc_new_0601 /path/CC_new_0601_0630.jsonl /path/turn_audio \
    --dataset cc_new_0701 /path/CC_new_0701_0730.jsonl /path/turn_audio \
    --dataset car_all_0415 /path/car_all_0415_0424.jsonl /path/car_all_0415_0424_wavs \
    --out-dir ./data_v2 --wav-out-dir /data/v2_wav_trimmed --workers 32

# 100 条 overfit 自检（注意 --limit 是**每个**数据集，3 个数据集会得到约 300 条）
python prepare_v2_data.py --dataset ... --out-dir ./data_v2_debug --limit 100
```

**输出**：`train.json` / `validate.json`（官方格式）、`manifest.jsonl`（可追溯）、
`stats.json` + `stats.txt`（统计报告）

**产出的样本长这样**（注意：**没有 `system` 段** = 无 ref）

```json
[
  {"role": "user",
   "content": [{"type": "text", "text": "请将这段文字转换为语音: 他妈，但他不是临汾"}]},
  {"role": "assistant",
   "thinking": true,
   "Chain-of-thought": "[证据] …\n[理由] …\n[拒识结果] 拒识",
   "content": [{"type": "text",  "text": "他妈，但他不是临汾"},
               {"type": "audio", "audio": "/abs/path/xxx.wav"}]}
]
```

`content` 顺序**必须**是 `[text, audio]`：`speech_dataset.py` 硬取
`content[-2]['text']` 和 `content[-1]['audio']`。

**VAD**

| `--vad` | 实现 |
|---|---|
| `energy`（默认） | `librosa.effects.trim(top_db=30)`，无额外依赖 |
| `silero` | 需 `--silero-path` 指本地仓库 |
| `none` | 不切 |

只切首尾、不动句中停顿——**句中停顿是腔调的一部分**，切了会破坏 V2 要学的东西。

**几处容易被误改的地方**

- **路径必须是绝对路径**。`speech_dataset.py:113` 用 `os.path.isfile()` 判断内容是
  音频还是文本，**路径不存在时不报错，而是把路径字符串当文本处理**——训练会静默
  退化成纯文本，且毫无征兆。
- **进程池建在分块循环内部**。`ProcessPoolExecutor` 一旦有 worker 异常终止就永久
  broken，后续所有 `map` 立即抛 `BrokenProcessPool`。池建在循环外的话，第 3 万条
  崩掉会导致剩下 40 万条一条都处理不到，而脚本仍"正常"输出 train.json。
- **参数变化时不删除已有产物**。`allow_skip=False` 时每条都会重算覆盖，旧产物永远
  不会被使用，删除纯属磁盘卫生。而无条件删除的代价极大：一次 `--limit 100` 的调试
  跑会抹掉全量 50-60GB 产物，且旧 `train.json` 仍指向这些路径（见上一条，不报错）。
  需要清理请用 `--clean-stale` 显式开启。
- **worker 崩溃比例 > 1% 时以退出码 2 退出**，避免调度脚本拿着残缺数据集继续跑训练。

### 3.2 `scripts/fsdp_config.json`

**`fsdp_use_orig_params: true` 不能改成 false。** `training_file/trainer.py:52-115`
是**按参数名**给 `input_local_transformer` / `local_transformer` 单独设 lr 的。
FSDP 默认把参数扁平化成 `FlatParameter`，名字全丢 —— 那套分组 lr 会**静默失效**，
不报错但训出来不对。

配置里带 `_comment` 前缀的字段是说明，transformers 解析时会忽略未知 key（已核实）。

### 3.3 两个训练启动脚本，别用错

| 脚本 | 适用 |
|---|---|
| `scripts/run_v2_cot_tts_npu.sh` | **ModelArts 昇腾作业**（集群一律用这个）。按作业约定写：`MA_VJ_NAME` 分支、`VC_WORKER_HOSTS`、不自设设备可见性（交给调度） |
| `scripts/train_multiGPU_torchrun.sh` | **裸机**。自设 `ASCEND_RT_VISIBLE_DEVICES`/`CUDA_VISIBLE_DEVICES`，单机多卡 |

在作业环境里用裸机那份会出问题：它自设设备可见性会和 ModelArts 调度打架。
环境细节见 `ENV_SURVEY.md`。

### 3.4 `scripts/train_multiGPU_torchrun.sh`（裸机）

```bash
DEVICES=0,1,2,3,4,5,6,7 bash train_multiGPU_torchrun.sh   # 8 卡全参 FSDP
DEVICES=0,1 FSDP_OFFLOAD=True bash ...                    # 卡少时 offload 到 CPU
SPEECH_LOSS_WEIGHTS=20-12-8-6-4-2-2-1-1 bash ...          # 调低文本 loss 权重
LORA=True SHARD=False bash ...                            # 回退 LoRA
```

设备类型自动探测（能 `import torch_npu` 就是昇腾），跟着切换：

| | NPU | GPU |
|---|---|---|
| 可见性变量 | `ASCEND_RT_VISIBLE_DEVICES` | `CUDA_VISIBLE_DEVICES` |
| 后端 | `hccl` | `nccl` |

**两处不能改回去的**

1. **`--fsdp` 必须传单个带引号的字符串**。它在 `HfArgumentParser` 里是单值 `str`
   （不是 `nargs="+"`），写成 `--fsdp full_shard auto_wrap` 会让 `auto_wrap` 变成
   未识别参数，`parse_args_into_dataclasses()` 直接报错。因此 `PARALLEL_ARGS` 用的
   是 **bash 数组**，调用处 `"${PARALLEL_ARGS[@]}"`。
2. **`NUM_WORKERS` 必须是 0**。`AudioDataSet.__getitem__` 内部会把 mel 送到
   cuda/npu 上跑 tokenizer encoder（`speech_dataset.py:80-95`）。DataLoader 默认
   fork，子进程里再初始化设备上下文会直接 `RuntimeError`；改 spawn 也不行——
   dataset 持有 7B 模型对象，pickle 会爆。**提速要靠离线预抽 audio codes，
   不是靠加 worker**（见 §6 待办）。

脚本启动前会检查 `transformers >= 4.41`：4.40 没有 `--eval_strategy`（只有
`evaluation_strategy`），且 `fsdp_config` 里的 JSON bool 会触发 `os.environ`
赋值 `TypeError`。

---

## 4. loss 是怎么算的

### 4.1 token 布局

`input_ids` 形状 `[9, T]`：第 0 行文本通道，第 1-8 行是 8 个 RVQ codebook。
文本 token 只占 `::4` 的位置，中间 3 格填 `-100`。**1 个 LM step = 1 个文本
token + 4 帧音频**。

音频 50 Hz（tokenizer 24kHz / hop 240 / ×2）→ `group_size=4` → **12.5 LM step/秒音频**。

`speech_mask = (labels[:,0,::4] == empty_idx)` —— **文本通道充当音频段的定位器**。

### 4.2 loss 区间

`labels_with_loss_segments` 记录要 ignore 的 `[start, end]`。`thinking=True` 时
end 落在 `<think>\n` 之后，所以：

```
<|im_start|>user … <|im_end|> <|im_start|>assistant <think>    ← 全部 -100
[证据]…[理由]…[拒识结果]… </think>                              ← 文本 loss
<|sostm|> [文本片段][音频片段]交错… <|eostm|> <|im_end|>          ← 文本 + 音频 loss
```

注意 assistant 的音频段走的是 `StreamingInputSegment`，**文本和音频是交错的**
（`text_segment_size=5` / `audio_segment_size=5`），不是「先文本后音频」。

### 4.3 两级加权

**第一级 · 文本通道内部**

```
真实文本 token → 1.0
<|empty|> 占位 → empty_loss_weight = 0.01
```

**第二级 · 文本 vs 8 个 RVQ 通道**

```
speech_loss_weights = "100-12-8-6-4-2-2-1-1"      总和 136
final = (text×100 + ch0×12 + … + ch7×1) / 136
```

### ⚠️ 最重要的一个旋钮

**文本占梯度的 100/136 = 73.5%，8 个音频通道合计才 26.5%。**

模型会优先学会写 CoT，音频跟随是次要目标。如果跑出来是
**「CoT 写得挺像，但腔调不跟随」**，第一个该调的是 `--speech_loss_weights`
的首位（比如降到 20），**而不是先怀疑方法不行**。

---

## 4.5 运行环境硬门槛

**Python ≥ 3.10。** `models/src_mimo_audio/modeling_mimo_audio.py` 有 31 处 PEP 604
写法（`Cache | None`、`int | None`…），py3.9 **import 即 TypeError**。集群现役的
`PyTorch-2.1.0/py3.9` 环境（服务 MindSpeed 的那套）**不能用**，必须新建。

同时 `transformers >= 4.41`（4.40 没有 `--eval_strategy`，且 fsdp_config 的 JSON bool
会触发 `os.environ` 赋值 TypeError）。启动脚本里已内置这两项预检。

---

## 4.6 冒烟测试结论（2026-08-14，已在真实模型上跑通）

在 8×H200 开发机上用**真实权重** + 40 条合成音频跑通了整条链，
**上游那条从未跑通的 CoT 训练路径现已验证可用**。

| 验证项 | 结果 |
|---|---|
| 单卡全参微调（无 FSDP） | ✅ 8018.59M 参数 100% 可训练，loss 3.49 → 1.28 |
| 多卡 FSDP FULL_SHARD | ✅ loss 3.69 → 1.19 |
| **CoT 落在 loss 区间** | ✅ 见下，用真实 tokenizer 解码确认 |
| checkpoint 可加载 | ✅ config.json + 4 分片 + index；719 个参数名与原模型**完全一致**，无 `_fsdp_wrapped_module` 残留，形状全对 |
| 语音生成头确实在训 | ✅ `local_transformer_lm_heads.0` / `speech_embeddings.0` 权重都有更新 |

用真实 tokenizer 解码出的 loss 边界（**这是 V2 最关键的一条**）：

```
被 mask：  <|im_start|>user\n请将这段文字转换为语音: 导航到公司<|im_end|>\n
          <|im_start|>assistant\n<think>\n
计入 loss：[证据] 用户发出明确的导航请求；指令简短清晰，为对车机发令。
          [理由] 用户明确发出导航指令，应予响应。
          [拒识结果] 识别</think>\n<|sostm|>导航到公司<|eot|><|eostm|><|im_end|>\n
```

mask 精确卡在 `<think>\n` 之后，CoT 全部进 loss——设计与实现对上了。

复现用的开发环境：`/mnt/data1/swx/uv_env/mimo_audio`（py3.12.11 / torch 2.6.0+cu124 /
transformers 4.49.0）；模型 `/mnt/nas_ssd/twx1300997/git/ssd_model/`。

> 注意：`tensorboard` 不在 `requirements.txt` 里，而 HF Trainer 在
> `--report_to tensorboard` 且包缺失时是**直接 RuntimeError 退出**（不是降级）。
> 启动脚本已加自动探测，缺失时降级为 `none`。集群新建环境时会踩同样的坑。

---

## 5. 已知限制

1. **采样率**：tokenizer 是 24kHz，数据是 16kHz。`resample_audio_if_needed` 会自动
   上采样，跑得通，但 8kHz 以上无真实内容 → **合成音频会发闷，CER 受影响**。
   腔调不受影响（韵律/基频/共振峰都在 8kHz 以下）。
   **验收时把「音质」和「腔调」分开判**，别因为闷就误判不过关。
2. **energy VAD 抓不到全静音文件**。`librosa.effects.trim` 的阈值是**相对文件自身
   峰值**的——一个整体极安静、没有人声的文件，底噪就是峰值，整段会被保留，
   `--min-dur` 也拦不住。后果是纯噪声样本可能混进训练集。
   已知并接受（约束：音频预处理只做 VAD）。建议全量跑完后**抽听
   `trimmed_ratio` 最高的那批**确认。
3. **CoT 里有历史引用**。gemini 是 `full_session_review` 打的标，evidence 里大量
   出现「与上一轮意图连贯」这类引用，而 V2 模型看不到上下文。这部分在文本 loss 上
   是**不可学的噪声**（是拖慢，不是错误监督）。**刻意保留**——V3 会加文本历史，
   届时自动变得可验证，现在滤掉是白做功。
4. **无 ref 会导致音色坍缩**。V2/V3 无所谓；V4 要命（S1/S2 会是同一个嗓音，
   「换人说话」这个 reject 的核心信号合不出来）。V2 的验收项里应加一条
   **无 ref 条件下的音色多样性**观测，用来决定 V4 的方案。

---

## 6. 待办

| # | 事项 | 说明 |
|---|---|---|
| 1 | **100 条 overfit 自检** | 优先级最高。既验证数据格式和路径，又能把 NPU + FSDP 这条链路一次性趟通。合出的音频应能逐字复现训练集 |
| 2 | 离线预抽 audio codes | 当前每 epoch 每条样本都要重跑一次 tokenizer encoder，且 `NUM_WORKERS=0` 全在主进程串行。这是训练吞吐的主要瓶颈 |
| 3 | 探针集（20 句 × CoT 错配矩阵） | 见下 |
| 4 | 确认 `car_all_0415_0424_wavs/` 里约 48.3w 未被 jsonl 引用的 wav 是什么 | 若是同批未打标录音，可作 V4 的同域音色池 |

### 关于验收：CoT 错配矩阵

| 档 | 文本 | CoT | 看什么 |
|---|---|---|---|
| 1 | accept 句 | accept CoT | 基线 |
| 2 | accept 句 | **reject CoT** | ← 腔调跟谁走 |
| 3 | reject 句 | **accept CoT** | ← 腔调跟谁走 |
| 4 | reject 句 | reject CoT | 基线 |

**2、3 档是判据**：腔调跟 CoT 变 → CoT 真的在控制；腔调跟文本走 → 模型绕过了
CoT（真实数据里文本与标签高度相关，模型完全可以只看文本），V2 不过关。

只测「对机版 / 对人版」是不够的——那两档文本和 CoT 同向，**测不出模型在听谁的**。

V2 最大的失败风险是**假阴性**：CoT 设计没问题，但训练时它从未被需要过，于是推理时
模型不理你，而我们会误判整条路线不可行。
