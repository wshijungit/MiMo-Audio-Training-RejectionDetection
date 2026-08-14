#!/bin/bash
# ==========================================================================
# V2 CoT-TTS 训练：ModelArts 昇腾 NPU 作业启动脚本
#
# 约定照搬集群现有脚本（infer_al_cls.sh / pretrain_minmo_*.sh）：
#   - 有 MA_VJ_NAME → ModelArts 训练作业：work_root=/opt/huawei，
#     卡数/主机数/rank 全部来自作业环境变量，支持多机
#   - 无 MA_VJ_NAME → DevContainer 调试：work_root=/home/ma-user/work，
#     4 卡 localhost 单机
#   - 设备可见性由 ModelArts 调度控制，本脚本**不设** ASCEND_RT_VISIBLE_DEVICES
#     （仓库里 train_multiGPU_torchrun.sh 是裸机逻辑，不要在这台作业环境里混用）
#   - 后端统一 nccl：torch_npu 会自动把 nccl 映射到 hccl，集群所有脚本都这么跑
#
# 用法（ModelArts 作业的启动命令；所有路径/超参均可用环境变量覆盖）：
#   MODEL_PATH=/opt/huawei/quoteModel/.../MiMo-Audio-7B-Instruct \
#   DATA_PATH=/opt/huawei/dataset/duplex_whj_data/v2_cot_tts/train.json \
#   bash mimo_audio_train/scripts/run_v2_cot_tts_npu.sh
#
# 作业镜像要求（conda 环境若不固定，留空 CONDA_ENV 用镜像默认 python）：
#   - torch_npu 与 torch 版本匹配（CANN 配套 wheel）
#   - transformers >= 4.41（requirements.txt 写的是 4.49.0）
#   - Python >= 3.10：仓库代码用了 `X | None` 注解（PEP 604），py3.9 直接 TypeError
# ==========================================================================

set -e

# ---- CANN 环境（路径兼容两种挂载约定）----
source "${CANN_DIR:-/usr/local/Ascend}"/ascend-toolkit/set_env.sh

# ---- 可选 conda 环境激活 ----
# 留空 = 用作业镜像默认 python；指定则激活（如 CONDA_ENV=PyTorch-2.1.0）
if [ -n "${CONDA_ENV:-}" ]; then
    CONDA_SH="${CONDA_SH:-/home/ma-user/anaconda3/etc/profile.d/conda.sh}"
    [ -f "$CONDA_SH" ] && source "$CONDA_SH" && conda activate "$CONDA_ENV"
fi

# ---- Ascend 标准环境变量（与集群训练脚本一致）----
export HCCL_CONNECT_TIMEOUT=${HCCL_CONNECT_TIMEOUT:-3600}   # 建链超时，数据大首个 step 慢时调大
export HCCL_EXEC_TIMEOUT=${HCCL_EXEC_TIMEOUT:-7200}         # 卡间执行同步超时（save checkpoint 会卡）
export HCCL_ASYNC_ERROR_HANDLING=1
export CUDA_DEVICE_MAX_CONNECTIONS=1
export ASCEND_SLOG_PRINT_TO_STDOUT=0
export ASCEND_GLOBAL_LOG_LEVEL=3
export COMBINED_ENABLE=1
export CPU_AFFINITY_CONF=2
export NPU_ASD_ENABLE=0
export ASCEND_LAUNCH_BLOCKING=1
export PYTORCH_NPU_ALLOC_CONF=${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}
export TOKENIZERS_PARALLELISM=1
export OMP_NUM_THREADS=1

SCRIPT_DIR=$(cd $(dirname "${BASH_SOURCE[0]}"); pwd)
PROJECT_DIR=$(cd "${SCRIPT_DIR}/../.."; pwd)   # 仓库根
export PYTHONPATH=${PROJECT_DIR}:${PYTHONPATH}

npu-smi info

# ==========================================================================
# ---- 分布式环境：DevContainer vs ModelArts 训练作业 ----
# ==========================================================================
MASTER_PORT=${MASTER_PORT:-29501}

if [[ -z "${MA_VJ_NAME}" ]]; then   # DevContainer 调试
    work_root=/home/ma-user/work
    GPUS_PER_NODE=${NPUS_PER_NODE:-4}          # 按本机实际卡数改
    MASTER_ADDR=localhost
    NNODES=1
    NODE_RANK=0
    # 调试环境可能残留上一次没杀干净的进程，按输出目录清理
    pkill -9 -f "train.py.*--output_dir ${OUTPUT_DIR:-__never__}" 2>/dev/null || true
else    # ModelArts 训练作业
    work_root=/opt/huawei
    GPUS_PER_NODE=${MA_NUM_GPUS:-8}
    NNODES=${MA_NUM_HOSTS:-1}
    if [ ${NNODES} -gt 1 ]; then
        NODE_RANK=$VC_TASK_INDEX
    else
        NODE_RANK=0
    fi
    # 两种解析约定都支持：优先 VC_WORKER_HOSTS（infer 脚本用），
    # 否则 ping 解析（pretrain 脚本用）
    if [ -n "${VC_WORKER_HOSTS:-}" ]; then
        MASTER_ADDR="${VC_WORKER_HOSTS%%,*}"
    else
        MASTER_ADDR="${MA_VJ_NAME}-${MA_TASK_NAME}-0.${MA_VJ_NAME}"
        MASTER_ADDR=$(ping "$MASTER_ADDR" -c 1 | sed '1{s/[^(]*(//;s/).*//;q}')
    fi
fi
WORLD_SIZE=$((GPUS_PER_NODE * NNODES))

# ==========================================================================
# ---- 路径（TODO：作业环境里换成集群 SFS 上真实路径）----
# ==========================================================================
# DevContainer：指向本机下载目录 /home/ma-user/work/dataset/wsj-mimo-data/Mimo-audio-ckpt
# 作业环境：把 ckpt 同步到同相对路径，或直接用 MODEL_PATH/SPEECH_TOKENIZER_PATH 覆盖
CKPT_DIR=${CKPT_DIR:-${work_root}/dataset/wsj-mimo-data/Mimo-audio-ckpt}
MODEL_PATH=${MODEL_PATH:-${CKPT_DIR}/MiMo-Audio-7B-Instruct}
SPEECH_TOKENIZER_PATH=${SPEECH_TOKENIZER_PATH:-${CKPT_DIR}/MiMo-Audio-Tokenizer}
# prepare_v2_data.py 的产物（含 wav 的绝对路径，必须在集群 SFS 上）
DATA_PATH=${DATA_PATH:-${work_root}/dataset/duplex_whj_data/v2_cot_tts/train.json}
VALID_PATH=${VALID_PATH:-${work_root}/dataset/duplex_whj_data/v2_cot_tts/validate.json}
RUN_NAME=${RUN_NAME:-v1}
OUTPUT_DIR=${OUTPUT_DIR:-${work_root}/quoteModel/duplex_whj_exp/v2_cot_tts/${RUN_NAME}}
LOGDIR=${LOGDIR:-${OUTPUT_DIR}/logs}

# ---- 并行策略 ----
# 全参微调 7B ≈ 112GB（bf16 参数 14 + 梯度 14 + AdamW fp32 状态 84），单卡放不下，
# 默认 FSDP FULL_SHARD；卡少加 FSDP_OFFLOAD=True offload 到 CPU；LoRA 回退设
# LORA=True SHARD=False。
LORA=${LORA:-False}
SHARD=${SHARD:-True}
FSDP_OFFLOAD=${FSDP_OFFLOAD:-False}
FSDP_CONFIG=${FSDP_CONFIG:-${SCRIPT_DIR}/fsdp_config.json}
DDP_BACKEND=${DDP_BACKEND:-nccl}   # torch_npu 映射 nccl→hccl，与集群惯例一致

# --fsdp 在 HfArgumentParser 里是单值 str（不是 nargs="+"），
# 必须作为**一个带引号的字符串**传入，否则 "auto_wrap" 变成未识别参数直接报错。
if [ "$SHARD" = "True" ]; then
    [ -f "$FSDP_CONFIG" ] || { echo "❌ 找不到 FSDP 配置: $FSDP_CONFIG"; exit 1; }
    if [ "$FSDP_OFFLOAD" = "True" ]; then
        PARALLEL_ARGS=(--fsdp "full_shard auto_wrap offload" --fsdp_config "$FSDP_CONFIG")
    else
        PARALLEL_ARGS=(--fsdp "full_shard auto_wrap" --fsdp_config "$FSDP_CONFIG")
    fi
else
    # 不分片：LoRA 下大量参数冻结，DDP 需要 find_unused_parameters
    PARALLEL_ARGS=(--ddp_find_unused_parameters True)
fi

# ---- 超参 ----
BATCH_SIZE=${BATCH_SIZE:-4}
GRAD_ACCUM=${GRAD_ACCUM:-4}
EPOCHS=${EPOCHS:-1}
LR=${LR:-2e-5}
SEED=${SEED:-42}
# 文本 : 8 个 RVQ 通道的 loss 权重。首位是文本，默认 100 占总权重 100/136 = 73.5%。
# 若出现「CoT 学得像但腔调不跟随」，优先调低首位（见 V2_README §4.3）。
SPEECH_LOSS_WEIGHTS=${SPEECH_LOSS_WEIGHTS:-"100-12-8-6-4-2-2-1-1"}
GRAD_CKPT=${GRAD_CKPT:-True}
SAVE_STEPS=${SAVE_STEPS:-1000}
EVAL_STEPS=${EVAL_STEPS:-1000}
# 必须为 0：AudioDataSet.__getitem__ 内部会在设备上跑 tokenizer encoder，
# DataLoader fork 子进程再初始化设备上下文会直接 RuntimeError（详见 V2_README §3.3）。
NUM_WORKERS=${NUM_WORKERS:-0}

# ---- 启动前检查 ----
python - <<'PYCHK' || exit 1
import sys
try:
    import torch_npu  # noqa
except Exception as e:
    print(f"❌ import torch_npu 失败: {e}"); sys.exit(1)
try:
    import transformers
except ImportError:
    print("❌ 未安装 transformers"); sys.exit(1)
v = tuple(int(x) for x in transformers.__version__.split(".")[:2])
if v < (4, 41):
    print(f"❌ transformers {transformers.__version__} 过低：--eval_strategy 与 fsdp_config "
          f"的 bool 值都会失败，需 >= 4.41（requirements 写的是 4.49.0）")
    sys.exit(1)
print(f"✅ torch_npu + transformers {transformers.__version__} 就绪")
PYCHK

for p in "$MODEL_PATH" "$SPEECH_TOKENIZER_PATH" "$DATA_PATH" "$VALID_PATH"; do
    [ -e "$p" ] || { echo "❌ 路径不存在: $p"; exit 1; }
done

mkdir -p "$OUTPUT_DIR" "$LOGDIR"

echo "Training Configuration:"
echo "  模式:              $([ "$LORA" = "True" ] && echo "LoRA" || echo "全参微调")"
echo "  并行:              $([ "$SHARD" = "True" ] && echo "FSDP FULL_SHARD$([ "$FSDP_OFFLOAD" = "True" ] && echo " + CPU offload")" || echo "DDP")"
echo "  设备:              ${GPUS_PER_NODE} 卡 x ${NNODES} 节点 (world_size $WORLD_SIZE, backend $DDP_BACKEND)"
echo "  per-device bs:     $BATCH_SIZE  x  grad_accum $GRAD_ACCUM"
echo "  全局 batch:        $((BATCH_SIZE * GRAD_ACCUM * WORLD_SIZE))"
echo "  learning rate:     $LR"
echo "  speech_loss_wts:   $SPEECH_LOSS_WEIGHTS"
echo "  数据:              $DATA_PATH"
echo "  输出:              $OUTPUT_DIR"
if [ "$SHARD" = "True" ]; then
    echo "  磁盘预估:          每个 checkpoint ≈ 14GB 模型 + ~56GB 优化器状态；"
    echo "                     save_total_limit=3 时约需 210GB"
fi

# ==========================================================================
# ---- 训练 ----
# ==========================================================================
logfile=train_v2_$(date +%Y%m%d_%H%M%S).log
cd "${PROJECT_DIR}"

torchrun \
    --nproc_per_node=$GPUS_PER_NODE \
    --nnodes=$NNODES \
    --node_rank=$NODE_RANK \
    --master_addr=$MASTER_ADDR \
    --master_port=$MASTER_PORT \
    "${PROJECT_DIR}/mimo_audio_train/train.py" \
    --model_name_or_path "$MODEL_PATH" \
    --speech_tokenizer_name_or_path "$SPEECH_TOKENIZER_PATH" \
    --data_path "$DATA_PATH" \
    --validate_path "$VALID_PATH" \
    --output_dir "$OUTPUT_DIR" \
    "${PARALLEL_ARGS[@]}" \
    --per_device_train_batch_size $BATCH_SIZE \
    --per_device_eval_batch_size $BATCH_SIZE \
    --gradient_accumulation_steps $GRAD_ACCUM \
    --num_train_epochs $EPOCHS \
    --learning_rate $LR \
    --speech_loss_weights "$SPEECH_LOSS_WEIGHTS" \
    --weight_decay 0.01 \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --seed $SEED \
    --logging_steps 1 \
    --save_steps $SAVE_STEPS \
    --eval_steps $EVAL_STEPS \
    --save_total_limit 3 \
    --eval_strategy "steps" \
    --bf16 True \
    --gradient_checkpointing $GRAD_CKPT \
    --dataloader_num_workers $NUM_WORKERS \
    --report_to tensorboard \
    --logging_first_step True \
    --log_level info \
    --disable_tqdm False \
    --lora_enable $LORA \
    --ddp_backend $DDP_BACKEND \
    --ddp_timeout 3600 \
    2>&1 | tee ${LOGDIR}/${logfile}

chmod 440 ${LOGDIR}/${logfile}

if [ ${PIPESTATUS[0]} -eq 0 ]; then
    echo "✅ Training Finished！"
    echo "📁 Ckpt saved at: $OUTPUT_DIR"
else
    echo "❌ Training Error，请查看 ${LOGDIR}/${logfile}"
    exit 1
fi
