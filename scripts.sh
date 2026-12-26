#!/usr/bin/env bash
# 用 Bash 运行。相对路径一律从 AA-CLIP 项目根目录解析。
set -euo pipefail
cd "$(dirname "$0")"

# 常用配置。例：IMAGE_EPOCH=5 SAVE_PATH=ckpt/short bash scripts.sh train
PYTHON=${PYTHON:-python}
DATA_DIR=${DATA_DIR:-../data}
SAVE_PATH=${SAVE_PATH:-ckpt/baseline}
TRAIN_DATASET=${TRAIN_DATASET:-VisA}
TRAIN_ROOT=${TRAIN_ROOT:-$DATA_DIR/$TRAIN_DATASET}
SHOT=${SHOT:-0}
TEXT_EPOCH=${TEXT_EPOCH:-5}
IMAGE_EPOCH=${IMAGE_EPOCH:-20}
TEXT_BATCH_SIZE=${TEXT_BATCH_SIZE:-16}
IMAGE_BATCH_SIZE=${IMAGE_BATCH_SIZE:-2}
TEST_BATCH_SIZE=${TEST_BATCH_SIZE:-32}
TEXT_LR=${TEXT_LR:-1e-5}
IMAGE_LR=${IMAGE_LR:-5e-4}

usage() {
    cat <<'HELP'
用法：bash scripts.sh [--dry-run] [train|test|all] [测试数据集 ...]
  train      仅训练（默认），包含文本和视觉两个阶段
  test       仅评估，默认测试 MVTec 的所有已保存轮次
  all        先训练再评估，默认测试 MVTec 的最后一个目标轮次
  --dry-run  只打印命令，不检查文件或执行 Python

示例：
  bash scripts.sh --dry-run all
  DATA_DIR=/datasets SAVE_PATH=ckpt/run1 bash scripts.sh train
  TEST_EPOCH=10 VISUALIZE=1 bash scripts.sh test MVTec
  DEVICE=cuda bash scripts.sh all MVTec BTAD MPDD
  SHOT=16 SAVE_PATH=ckpt/shot16 bash scripts.sh train

DATA_DIR 下按数据集名放图像目录。也可以用 TRAIN_ROOT 或单数据集的
TEST_ROOT 直接指定图像根目录。SHOT=0 使用全量数据；正数需要对应的
N-shot.jsonl。TEST_EPOCH=all 评估全部轮次。DEVICE 留空时由 PyTorch 选择。
HELP
}

fail() {
    printf '错误：%s\n' "$*" >&2
    exit 2
}

dry_run=0
if [[ ${1:-} == --dry-run ]]; then
    dry_run=1
    shift
fi
mode=${1:-train}
if (( $# )); then shift; fi
case "$mode" in
    -h|--help) usage; exit 0 ;;
    train) (( $# == 0 )) || fail "训练集请通过 TRAIN_DATASET 指定" ;;
    test|all) if (( $# == 0 )); then set -- MVTec; fi ;;
    *) usage >&2; exit 2 ;;
esac

# 使用数组传递参数，路径包含空格时仍是一个参数。
common=(--save_path "$SAVE_PATH" --num_workers "${NUM_WORKERS:-0}" --seed "${SEED:-111}")
if [[ -n ${DEVICE:-} ]]; then common+=(--device "$DEVICE"); fi

run() {
    printf '+'
    printf ' %q' "$@"
    printf '\n'
    if (( ! dry_run )); then "$@"; fi
}

check_data() {
    local metadata="dataset/metadata/$1/$2-shot.jsonl"
    [[ -s "$metadata" ]] || fail "缺少元数据 $metadata"
    [[ -d "$3" ]] || fail "找不到 $1 的图像根目录 $3，请设置 DATA_DIR 或对应的 ROOT"
}

if (( ! dry_run )); then
    command -v "$PYTHON" >/dev/null || fail "找不到 $PYTHON，请激活 Python 环境或设置 PYTHON"
    [[ -s backbone/ViT-L-14-336px.pt ]] || fail "缺少预训练权重 backbone/ViT-L-14-336px.pt"
fi

# 训练参数只交给 train.py。SHOT=0 和 N-shot 对应不同的元数据文件。
if [[ $mode != test ]]; then
    [[ $SHOT =~ ^(0|[1-9][0-9]*)$ ]] || fail "SHOT 必须为非负整数"
    split=full
    train_args=(--training_mode full_shot)
    if (( SHOT > 0 )); then
        split=$SHOT
        train_args=(--training_mode few_shot --shot "$SHOT")
    fi
    if (( ! dry_run )); then check_data "$TRAIN_DATASET" "$split" "$TRAIN_ROOT"; fi
fi

# 在启动长时间训练前，先检查 all 模式的测试路径。
if [[ $mode != train ]]; then
    if [[ -n ${TEST_ROOT:-} && $# -gt 1 ]]; then
        fail "TEST_ROOT 仅用于单个测试集，多数据集请设置 DATA_DIR"
    fi
    epoch=${TEST_EPOCH:-all}
    if [[ $mode == all ]]; then
        [[ $IMAGE_EPOCH =~ ^[1-9][0-9]*$ ]] || fail "all 模式需要 IMAGE_EPOCH 大于 0"
        epoch=${TEST_EPOCH:-$IMAGE_EPOCH}
    fi
    test_args=(--batch_size "$TEST_BATCH_SIZE")
    if [[ $epoch != all ]]; then
        [[ $epoch =~ ^[1-9][0-9]*$ ]] || fail "TEST_EPOCH 请指定正整数或 all"
        test_args+=(--epoch "$epoch")
    fi
    if [[ ${VISUALIZE:-0} == 1 ]]; then test_args+=(--visualize); fi
    if (( ! dry_run )); then
        for dataset in "$@"; do
            check_data "$dataset" full "${TEST_ROOT:-$DATA_DIR/$dataset}"
        done
    fi
fi

if [[ $mode != test ]]; then
    run "$PYTHON" train.py "${common[@]}" "${train_args[@]}" \
        --dataset "$TRAIN_DATASET" --data_root "$TRAIN_ROOT" \
        --text_epoch "$TEXT_EPOCH" --image_epoch "$IMAGE_EPOCH" \
        --text_batch_size "$TEXT_BATCH_SIZE" --image_batch_size "$IMAGE_BATCH_SIZE" \
        --text_lr "$TEXT_LR" --image_lr "$IMAGE_LR" --img_size "${IMG_SIZE:-518}"
fi

if [[ $mode != train ]]; then
    for dataset in "$@"; do
        run "$PYTHON" test.py "${common[@]}" "${test_args[@]}" \
            --dataset "$dataset" --data_root "${TEST_ROOT:-$DATA_DIR/$dataset}"
    done
fi
