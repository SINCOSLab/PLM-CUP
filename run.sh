#!/bin/sh
set -e

MODEL=""
DATA_PATH=""
PRETRAIN_PATH=""
PRETRAIN_MODEL="gpt2"
SAVE_PATH=""
BATCH_SIZE=64
EPOCHS=500
LEARNING_RATE=0.0005
DEVICE="cuda:0"
GPT_LAYERS=6
USE_LORA="True"
TRAIN_RATIO=100
IS_TRANSFER="False"
LOAD_MODEL=""
PRETRAINED_MODEL_PATH=""
SOURCE_NODES=""
SEED=42
LORA_R=16
LORA_ALPHA=64
NUM_NODES=225
INPUT_LEN=6
OUTPUT_LEN=1
U_VAL=0
NUM_WORKERS=-1
FIX_MODE="engineering"
ATTENTION_MODE="auto"
PRUNE_UNUSED_BRANCHES="auto"
LR_SCHEDULE_MODE="auto"
WARMUP_EPOCHS=5
AMP_MODE="auto"
PLM_HOOK_POINT="auto"
REG_METHOD="simple_cosine"
REG_PHI=0.01

while [ $# -gt 0 ]; do
    case "$1" in
        --model) MODEL="$2"; shift 2 ;;
        --data) DATA_PATH="$2"; shift 2 ;;
        --pretrain_path) PRETRAIN_PATH="$2"; shift 2 ;;
        --pretrain_model) PRETRAIN_MODEL="$2"; shift 2 ;;
        --save) SAVE_PATH="$2"; shift 2 ;;
        --batch_size) BATCH_SIZE="$2"; shift 2 ;;
        --epochs) EPOCHS="$2"; shift 2 ;;
        --learning_rate) LEARNING_RATE="$2"; shift 2 ;;
        --device) DEVICE="$2"; shift 2 ;;
        --gpt_layers) GPT_LAYERS="$2"; shift 2 ;;
        --use_lora) USE_LORA="$2"; shift 2 ;;
        --train_ratio) TRAIN_RATIO="$2"; shift 2 ;;
        --is_transfer) IS_TRANSFER="$2"; shift 2 ;;
        --load_model) LOAD_MODEL="$2"; shift 2 ;;
        --pretrained_model_path) PRETRAINED_MODEL_PATH="$2"; shift 2 ;;
        --source_nodes) SOURCE_NODES="$2"; shift 2 ;;
        --seed) SEED="$2"; shift 2 ;;
        --lora_r) LORA_R="$2"; shift 2 ;;
        --lora_alpha) LORA_ALPHA="$2"; shift 2 ;;
        --num_nodes) NUM_NODES="$2"; shift 2 ;;
        --input_len) INPUT_LEN="$2"; shift 2 ;;
        --output_len) OUTPUT_LEN="$2"; shift 2 ;;
        --U) U_VAL="$2"; shift 2 ;;
        --num_workers) NUM_WORKERS="$2"; shift 2 ;;
        --fix_mode) FIX_MODE="$2"; shift 2 ;;
        --attention_mode) ATTENTION_MODE="$2"; shift 2 ;;
        --prune_unused_branches) PRUNE_UNUSED_BRANCHES="$2"; shift 2 ;;
        --lr_schedule_mode) LR_SCHEDULE_MODE="$2"; shift 2 ;;
        --warmup_epochs) WARMUP_EPOCHS="$2"; shift 2 ;;
        --amp_mode) AMP_MODE="$2"; shift 2 ;;
        --plm_hook_point) PLM_HOOK_POINT="$2"; shift 2 ;;
        --reg_method) REG_METHOD="$2"; shift 2 ;;
        --reg_phi) REG_PHI="$2"; shift 2 ;;
        *)
            echo "Unknown option: $1" >&2
            exit 1
            ;;
    esac
done

if [ -z "$MODEL" ] || [ -z "$DATA_PATH" ] || [ -z "$PRETRAIN_PATH" ]; then
    echo "Usage: sh run.sh --model MODEL_NAME --data /full/path/to/data --pretrain_path /full/path/to/pretrained/model"
    exit 1
fi

case "$IS_TRANSFER" in
    True|true|TRUE)
        if [ -z "$SOURCE_NODES" ]; then
            SOURCE_NODES="$NUM_NODES"
        fi
        if [ -z "$PRETRAINED_MODEL_PATH" ] && [ -n "$LOAD_MODEL" ] && [ -f "${LOAD_MODEL}_A.pth" ]; then
            PRETRAINED_MODEL_PATH="$LOAD_MODEL"
            LOAD_MODEL=""
        fi
        ;;
esac

set -- python main.py \
    --model "$MODEL" \
    --data "$DATA_PATH" \
    --gpt_path "$PRETRAIN_PATH" \
    --pretrain_model "$PRETRAIN_MODEL" \
    --batch_size "$BATCH_SIZE" \
    --epochs "$EPOCHS" \
    --learning_rate "$LEARNING_RATE" \
    --device "$DEVICE" \
    --gpt_layers "$GPT_LAYERS" \
    --use_lora "$USE_LORA" \
    --train_ratio "$TRAIN_RATIO" \
    --is_transfer "$IS_TRANSFER" \
    --seed "$SEED" \
    --input_dim 3 \
    --channels 64 \
    --num_nodes "$NUM_NODES" \
    --input_len "$INPUT_LEN" \
    --output_len "$OUTPUT_LEN" \
    --dropout 0.1 \
    --weight_decay 0.0001 \
    --print_every 50 \
    --es_patience 100 \
    --lr_decay 0.2 \
    --lr_decay_patience 30 \
    --min_learning_rate 0.00005 \
    --lora_r "$LORA_R" \
    --lora_alpha "$LORA_ALPHA" \
    --U "$U_VAL" \
    --num_workers "$NUM_WORKERS" \
    --fix_mode "$FIX_MODE" \
    --attention_mode "$ATTENTION_MODE" \
    --prune_unused_branches "$PRUNE_UNUSED_BRANCHES" \
    --lr_schedule_mode "$LR_SCHEDULE_MODE" \
    --warmup_epochs "$WARMUP_EPOCHS" \
    --amp_mode "$AMP_MODE" \
    --plm_hook_point "$PLM_HOOK_POINT" \
    --reg_method "$REG_METHOD" \
    --reg_phi "$REG_PHI"

if [ -n "$SAVE_PATH" ]; then
    set -- "$@" --save "$SAVE_PATH"
fi

if [ -n "$LOAD_MODEL" ]; then
    set -- "$@" --load_model "$LOAD_MODEL"
fi

if [ -n "$SOURCE_NODES" ]; then
    set -- "$@" --source_nodes "$SOURCE_NODES"
fi

if [ -n "$PRETRAINED_MODEL_PATH" ]; then
    set -- "$@" --pretrained_model_path "$PRETRAINED_MODEL_PATH"
fi

exec "$@"
