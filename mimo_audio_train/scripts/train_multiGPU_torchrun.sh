#!/bin/bash

echo "=== MiMo-Audio Multi-Device Training (NPU / GPU) ==="

# ============================================================
# 用法（全部参数支持环境变量覆盖）
#
#   DEVICES=0,1,2,3,4,5,6,7 bash train_multiGPU_torchrun.sh      # 8 卡全参 + FSDP
#   DEVICES=0,1 FSDP_OFFLOAD=True bash ...                       # 卡少时把参数 offload 到 CPU
#   SPEECH_LOSS_WEIGHTS=20-12-8-6-4-2-2-1-1 bash ...             # 调低文本 loss 权重
#   SHARD=False bash ...                                         # 关掉 FSDP（仅 LoRA 或调试用）
#   LORA=True SHARD=False bash ...                               # 回退 LoRA + 普通 DDP
#
# 设备类型自动探测（有 torch_npu 即为昇腾），也可用 DEVICE_TYPE=npu|gpu 强制指定。
# ============================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ---------- 1. 设备类型探测 ----------
if [ -z "$DEVICE_TYPE" ]; then
    if python3 -c "import torch_npu" 2>/dev/null; then
        DEVICE_TYPE=npu
    else
        DEVICE_TYPE=gpu
    fi
fi

DEVICES=${DEVICES:-"0,1,2,3,4,5,6,7"}
NUM_DEVICES=$(echo $DEVICES | tr ',' '\n' | grep -c .)

if [ "$DEVICE_TYPE" = "npu" ]; then
    export ASCEND_RT_VISIBLE_DEVICES=$DEVICES
    DDP_BACKEND=hccl
    # HCCL 超时（秒）。数据集大、首个 step 慢时调大。
    export HCCL_CONNECT_TIMEOUT=${HCCL_CONNECT_TIMEOUT:-3600}
    export HCCL_EXEC_TIMEOUT=${HCCL_EXEC_TIMEOUT:-3600}
    export ASCEND_LAUNCH_BLOCKING=${ASCEND_LAUNCH_BLOCKING:-0}
else
    export CUDA_VISIBLE_DEVICES=$DEVICES
    DDP_BACKEND=nccl
    export NCCL_ASYNC_ERROR_HANDLING=1
    export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
    if [ "${SLOW_NET:-0}" = "1" ]; then
        export NCCL_IB_DISABLE=1
        export NCCL_P2P_DISABLE=1
        export NCCL_NET=Socket
        export NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-eth0}
    fi
fi

# ---------- 2. 分布式 ----------
export MASTER_ADDR=${MASTER_ADDR:-localhost}
export MASTER_PORT=${MASTER_PORT:-29501}
export OMP_NUM_THREADS=1

# ---------- 3. 并行策略 ----------
# 全参微调 7B ≈ 112GB（bf16 参数 14 + 梯度 14 + AdamW fp32 状态 84），单卡放不下，
# 默认用 FSDP FULL_SHARD 把三者全部切分 → 每卡约 112/N GB + 激活。
LORA=${LORA:-False}
SHARD=${SHARD:-True}
FSDP_OFFLOAD=${FSDP_OFFLOAD:-False}
FSDP_CONFIG=${FSDP_CONFIG:-"$SCRIPT_DIR/fsdp_config.json"}

# 注意：--fsdp 在 HfArgumentParser 里是单值 str（不是 nargs="+"），
# 多个选项必须作为**一个带引号的字符串**传入，否则 "auto_wrap" 会变成
# 未识别参数导致 parse_args_into_dataclasses() 直接报错。
# 因此这里用数组而非字符串，调用处以 "${PARALLEL_ARGS[@]}" 展开。
if [ "$SHARD" = "True" ]; then
    if [ ! -f "$FSDP_CONFIG" ]; then
        echo "❌ 找不到 FSDP 配置: $FSDP_CONFIG"; exit 1
    fi
    if [ "$FSDP_OFFLOAD" = "True" ]; then
        PARALLEL_ARGS=(--fsdp "full_shard auto_wrap offload" --fsdp_config "$FSDP_CONFIG")
    else
        PARALLEL_ARGS=(--fsdp "full_shard auto_wrap" --fsdp_config "$FSDP_CONFIG")
    fi
else
    # 不分片：LoRA 下大量参数冻结，DDP 需要 find_unused_parameters
    PARALLEL_ARGS=(--ddp_find_unused_parameters True)
fi

# ---------- 4. 路径 ----------
MODEL_PATH=${MODEL_PATH:-"XiaomiMiMo/MiMo-Audio-7B-Instruct"}
SPEECH_TOKENIZER_PATH=${SPEECH_TOKENIZER_PATH:-"XiaomiMiMo/MiMo-Audio-Tokenizer"}
DATA_PATH=${DATA_PATH:-"data_list/example_train.json"}
VALID_PATH=${VALID_PATH:-"data_list/example_validate.json"}
OUTPUT_DIR=${OUTPUT_DIR:-"./checkpoints/mimo_audio"}

# ---------- 5. 超参 ----------
BATCH_SIZE=${BATCH_SIZE:-4}
GRAD_ACCUM=${GRAD_ACCUM:-4}
EPOCHS=${EPOCHS:-1}
LR=${LR:-2e-5}
# 文本 : 8 个 RVQ 通道的 loss 权重。首位是文本，默认 100 占总权重 100/136 = 73.5%。
# 若出现「CoT 学得像但腔调不跟随」，优先调低首位。
SPEECH_LOSS_WEIGHTS=${SPEECH_LOSS_WEIGHTS:-"100-12-8-6-4-2-2-1-1"}
GRAD_CKPT=${GRAD_CKPT:-True}
# tensorboard 不是 requirements.txt 的依赖，新建环境里常常没有，而 HF Trainer 在
# --report_to tensorboard 且包缺失时是直接 RuntimeError 退出（不是降级）。这里自动探测。
if [ -z "$REPORT_TO" ]; then
    if python3 -c "import tensorboard" 2>/dev/null || python3 -c "import tensorboardX" 2>/dev/null; then
        REPORT_TO=tensorboard
    else
        REPORT_TO=none
        echo "  提示: 未安装 tensorboard，--report_to 降级为 none"
    fi
fi
# 必须为 0：AudioDataSet.__getitem__ 内部会把 mel 送到 cuda/npu 上跑 tokenizer encoder
# （speech_dataset.py:80-95）。DataLoader 默认 fork，子进程里再初始化设备上下文会直接
# RuntimeError；改 spawn 也不行——dataset 持有 7B 模型对象，pickle 会爆。
# 提速要靠离线预抽 audio codes，不是靠加 worker。
NUM_WORKERS=${NUM_WORKERS:-0}

mkdir -p $OUTPUT_DIR ./logs

echo "Training Configuration:"
echo "  设备类型:          $DEVICE_TYPE   (后端 $DDP_BACKEND)"
echo "  设备:              $DEVICES  (共 $NUM_DEVICES 张)"
echo "  模式:              $([ "$LORA" = "True" ] && echo "LoRA" || echo "全参微调")"
echo "  并行:              $([ "$SHARD" = "True" ] && echo "FSDP FULL_SHARD$([ "$FSDP_OFFLOAD" = "True" ] && echo " + CPU offload")" || echo "DDP")"
echo "  per-device bs:     $BATCH_SIZE  x  grad_accum $GRAD_ACCUM  x  $NUM_DEVICES 卡"
echo "  全局 batch:        $((BATCH_SIZE * GRAD_ACCUM * NUM_DEVICES))"
echo "  learning rate:     $LR"
echo "  speech_loss_wts:   $SPEECH_LOSS_WEIGHTS"
echo "  数据:              $DATA_PATH"
echo "  输出:              $OUTPUT_DIR"
if [ "$SHARD" = "True" ]; then
    echo "  磁盘预估:          每个 checkpoint ≈ 14GB 模型 + ~56GB 优化器状态；"
    echo "                     save_total_limit=3 时约需 210GB"
fi

# transformers < 4.41 有两处硬失败：没有 --eval_strategy（只有 evaluation_strategy），
# 且 fsdp_config 里的 JSON bool 会触发 os.environ 赋值 TypeError。
python3 - <<'PYCHK' || exit 1
import sys
try:
    import transformers
except ImportError:
    print("❌ 未安装 transformers"); sys.exit(1)
v = tuple(int(x) for x in transformers.__version__.split(".")[:2])
if v < (4, 41):
    print(f"❌ transformers {transformers.__version__} 过低：--eval_strategy 与 fsdp_config "
          f"的 bool 值都会失败，需 >= 4.41（requirements 写的是 4.49.0）")
    sys.exit(1)
PYCHK

echo "Begin Training..."
torchrun \
    --nproc_per_node=$NUM_DEVICES \
    --master_port=$MASTER_PORT \
    train.py \
    --model_name_or_path $MODEL_PATH \
    --speech_tokenizer_name_or_path $SPEECH_TOKENIZER_PATH \
    --data_path $DATA_PATH \
    --validate_path $VALID_PATH \
    --output_dir $OUTPUT_DIR \
    "${PARALLEL_ARGS[@]}" \
    --per_device_train_batch_size $BATCH_SIZE \
    --per_device_eval_batch_size $BATCH_SIZE \
    --gradient_accumulation_steps $GRAD_ACCUM \
    --num_train_epochs $EPOCHS \
    --learning_rate $LR \
    --speech_loss_weights $SPEECH_LOSS_WEIGHTS \
    --weight_decay 0.01 \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --save_steps 1000 \
    --eval_steps 1000 \
    --save_total_limit 3 \
    --eval_strategy "steps" \
    --bf16 True \
    --gradient_checkpointing $GRAD_CKPT \
    --dataloader_num_workers $NUM_WORKERS \
    --report_to $REPORT_TO \
    --logging_first_step True \
    --log_level info \
    --disable_tqdm False \
    --lora_enable $LORA \
    --ddp_backend $DDP_BACKEND \
    --ddp_timeout 3600 \
    2>&1 | tee ./logs/mimo_audio_$(date +%Y%m%d_%H%M%S).log

if [ ${PIPESTATUS[0]} -eq 0 ]; then
    echo "✅ Training Finished！"
    echo "📁 Ckpt saved at: $OUTPUT_DIR"
else
    echo "❌ Training Error，请查看 ./logs/ 下最新日志"
fi
