#!/usr/bin/env bash
# 路径相对于 AA-CLIP 根目录。参数优先级为命令行、环境变量、默认值。
set -euo pipefail
cd -- "$(dirname -- "$0")"

PYTHON=${PYTHON:-python}
DATA_DIR=${DATA_DIR:-../datasets}
CHECKPOINT_DIR=${CHECKPOINT_DIR:-../checkpoints}
OUTPUT_DIR=${OUTPUT_DIR:-../outputs}
SEED=${SEED:-111}
TEXT_EPOCH=${TEXT_EPOCH:-5}
IMAGE_EPOCH=${IMAGE_EPOCH:-20}
TEXT_BATCH_SIZE=${TEXT_BATCH_SIZE:-16}
IMAGE_BATCH_SIZE=${IMAGE_BATCH_SIZE:-2}
TEST_BATCH_SIZE=${TEST_BATCH_SIZE:-8}
TEXT_LR=${TEXT_LR:-1e-5}
IMAGE_LR=${IMAGE_LR:-5e-4}

usage() {
    cat <<'HELP'
bash scripts.sh all [--skip-full] [--dry-run]
bash scripts.sh train --shot 16 [--text_epoch 5 --image_epoch 20]
bash scripts.sh test --shot full [--dataset MPDD --epoch 20 --visualize]

all    依次在 VisA 上训练 2、16、64-shot，每组都在 MPDD 上测试。
       默认额外测试已有的 full-shot 权重，--skip-full 跳过这组。
train  也可写作 tran。支持 train 16、train --shot 16、train --shot full。
test   默认测试 MPDD，--epoch all 测试所有保存的轮次。可写 test MPDD BTAD。

--seed 111     设置抽样与训练种子
--data_dir     数据集父目录，默认 ../datasets
--save_path    单次任务的权重目录，默认 ../checkpoints/<shot>-shot
--dry-run      只打印命令，不读写数据或启动 Python
也可通过环境变量指定参数，例如 SHOT=16 TEST_EPOCH=10 bash scripts.sh test MPDD
HELP
}

fail() { printf '错误：%s\n' "$*" >&2; exit 2; }
run() {
    printf '+'
    printf ' %q' "$@"
    printf '\n'
    if (( ! dry_run )); then "$@"; fi
}

dry_run=0
skip_full=0
if [[ ${1:-} == --dry-run ]]; then dry_run=1; shift; fi
mode=${1:-help}
case "$mode" in
    train|tran) mode=train ;;
    test|all) ;;
    help|-h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac
shift

# 位置参数可写 shot 或测试集名，其余选项同时支持 --image-epoch 和 --image_epoch。
common=()
train_args=()
datasets=()
dataset=
data_root=
while (( $# )); do
    case "$1" in
        --dry-run|--dry_run) dry_run=1 ;;
        --skip-full|--skip_full) skip_full=1 ;;
        --relu) common+=(--relu) ;;
        --visualize) VISUALIZE=1 ;;
        -h|--help) usage; exit 0 ;;
        --*)
            (( $# >= 2 )) || fail "$1 缺少参数值"
            option=${1#--}
            option=${option//-/_}
            case "$option" in
                shot) SHOT=$2 ;;
                dataset) dataset=$2 ;;
                data_dir) DATA_DIR=$2 ;;
                data_root) data_root=$2 ;;
                checkpoint_dir) CHECKPOINT_DIR=$2 ;;
                save_path) SAVE_PATH=$2 ;;
                output_dir) OUTPUT_DIR=$2 ;;
                epoch|test_epoch) TEST_EPOCH=$2 ;;
                batch_size|test_batch_size) TEST_BATCH_SIZE=$2 ;;
                seed) SEED=$2 ;;
                device) DEVICE=$2 ;;
                num_workers) NUM_WORKERS=$2 ;;
                img_size) IMG_SIZE=$2 ;;
                text_epoch) TEXT_EPOCH=$2 ;;
                image_epoch) IMAGE_EPOCH=$2 ;;
                text_batch_size) TEXT_BATCH_SIZE=$2 ;;
                image_batch_size) IMAGE_BATCH_SIZE=$2 ;;
                text_lr) TEXT_LR=$2 ;;
                image_lr) IMAGE_LR=$2 ;;
                text_adapt_until|image_adapt_until|text_adapt_weight|image_adapt_weight)
                    common+=("--$option" "$2") ;;
                text_norm_weight|surgery_until_layer) train_args+=("--$option" "$2") ;;
                *) fail "未知选项 $1" ;;
            esac
            shift ;;
        *)
            if [[ $1 =~ ^(full|[0-9]+)(-shot)?$ ]]; then
                SHOT=${1%-shot}
            elif [[ $mode == test && $1 != -* ]]; then
                datasets+=("$1")
            else
                fail "无法识别的参数 $1"
            fi ;;
    esac
    shift
done

if [[ $mode == all ]]; then
    [[ -z ${SHOT:-}${SAVE_PATH:-}${dataset:-}${data_root:-} ]] ||
        fail "all 使用固定的训练集、测试集和独立权重目录，请用 --data_dir 和 --checkpoint_dir"
    TRAIN_DATASET=VisA
    [[ $IMAGE_EPOCH =~ ^[1-9][0-9]*$ ]] || fail "all 的 image_epoch 必须为正整数"
else
    (( ! skip_full )) || fail "--skip-full 只适用于 all"
    if [[ $mode == train ]]; then
        [[ -n ${SHOT:-}${SAVE_PATH:-} ]] || fail "请指定 train --shot 2、16、64 或 full"
        TRAIN_DATASET=${dataset:-${TRAIN_DATASET:-VisA}}
        TRAIN_ROOT=${data_root:-${TRAIN_ROOT:-}}
    else
        TEST_ROOT=${data_root:-${TEST_ROOT:-}}
    fi
fi

SHOT=${SHOT:-full}
SHOT=${SHOT%-shot}
if [[ $SHOT == 0 ]]; then SHOT=full; fi
[[ $SHOT == full || $SHOT =~ ^[1-9][0-9]*$ ]] || fail "shot 必须为正整数或 full"
SAVE_PATH=${SAVE_PATH:-$CHECKPOINT_DIR/$SHOT-shot}
TRAIN_DATASET=${TRAIN_DATASET:-VisA}
TRAIN_ROOT=${TRAIN_ROOT:-$DATA_DIR/$TRAIN_DATASET}
TEST_EPOCH=${TEST_EPOCH:-$IMAGE_EPOCH}
if (( ${#datasets[@]} == 0 )); then
    datasets=("${dataset:-MPDD}")
elif [[ -n ${dataset:-} || ( -n ${TEST_ROOT:-} && ${#datasets[@]} -gt 1 ) ]]; then
    fail "多个测试集请用 test MPDD BTAD 并指定 --data_dir"
fi

common+=(--seed "$SEED" --num_workers "${NUM_WORKERS:-0}" --img_size "${IMG_SIZE:-518}")
if [[ -n ${DEVICE:-} ]]; then common+=(--device "$DEVICE"); fi
train_args+=(--text_epoch "$TEXT_EPOCH" --image_epoch "$IMAGE_EPOCH" \
    --text_batch_size "$TEXT_BATCH_SIZE" --image_batch_size "$IMAGE_BATCH_SIZE" \
    --text_lr "$TEXT_LR" --image_lr "$IMAGE_LR")
test_args=(--batch_size "$TEST_BATCH_SIZE")
if [[ $mode != train && $TEST_EPOCH != all ]]; then
    [[ $TEST_EPOCH =~ ^[1-9][0-9]*$ ]] || fail "测试轮次必须是正整数或 all"
    test_args+=(--epoch "$TEST_EPOCH")
fi
if [[ ${VISUALIZE:-0} == 1 ]]; then test_args+=(--visualize); fi

prepare() {
    run "$PYTHON" dataset/prepare_few_shot.py --dataset "$TRAIN_DATASET" \
        --data_root "$TRAIN_ROOT" --seed "$SEED" --shots "$@"
}

train_model() {
    local shot=$1 path=$2
    local args=(--training_mode full_shot)
    if [[ $shot != full ]]; then args=(--training_mode few_shot --shot "$shot"); fi
    run "$PYTHON" train.py "${common[@]}" "${args[@]}" \
        --dataset "$TRAIN_DATASET" --data_root "$TRAIN_ROOT" --save_path "$path" \
        "${train_args[@]}"
}

test_model() {
    local path=$1 name=$2
    run "$PYTHON" test.py "${common[@]}" "${test_args[@]}" \
        --dataset "$name" --data_root "${TEST_ROOT:-$DATA_DIR/$name}" --save_path "$path"
}

# test.py 输出固定的五列。保留原始指标顺序，只提取每个 CSV 的 Average 行。
summarize() {
    local dest="$OUTPUT_DIR/MPDD_summary_epoch_$TEST_EPOCH.csv"
    local k file name values average
    printf '汇总文件 %s\n' "$dest"
    if (( dry_run )); then return; fi
    local rows=("VisA shot,pixel AUC,pixel AP,image AUC,image AP")
    for k in "$@"; do
        file="$CHECKPOINT_DIR/$k-shot/MPDD_epoch_$TEST_EPOCH.csv"
        average=
        while IFS=, read -r name values; do
            if [[ $name == Average ]]; then average=${values%$'\r'}; fi
        done < "$file"
        [[ -n $average ]] || fail "$file 缺少 Average 行"
        rows+=("$k,$average")
    done
    mkdir -p "$OUTPUT_DIR"
    printf '%s\n' "${rows[@]}" > "$dest"
}

if (( ! dry_run )); then
    command -v "$PYTHON" >/dev/null || fail "找不到 $PYTHON，请激活训练环境"
    [[ -s backbone/ViT-L-14-336px.pt ]] || fail "缺少 backbone/ViT-L-14-336px.pt"
fi

case "$mode" in
    all)
        [[ $TEST_EPOCH != all && $TEST_EPOCH -le $IMAGE_EPOCH ]] ||
            fail "all 需要指定不超过 image_epoch 的单个测试轮次"
        if (( ! dry_run && ! skip_full )); then
            for file in text_adapter.pth "image_adapter_$TEST_EPOCH.pth"; do
                [[ -s $CHECKPOINT_DIR/full-shot/$file ]] ||
                    fail "缺少 full-shot/$file，可用 --skip-full 跳过全量组"
            done
        fi
        run "$PYTHON" dataset/prepare_few_shot.py --check-only --dataset MPDD \
            --data_root "${TEST_ROOT:-$DATA_DIR/MPDD}"
        shots=(2 16 64)
        prepare "${shots[@]}"
        for k in "${shots[@]}"; do
            train_model "$k" "$CHECKPOINT_DIR/$k-shot"
            test_model "$CHECKPOINT_DIR/$k-shot" MPDD
        done
        if (( ! skip_full )); then
            test_model "$CHECKPOINT_DIR/full-shot" MPDD
            shots+=(full)
        fi
        summarize "${shots[@]}" ;;
    train)
        if [[ $SHOT != full ]]; then
            prepare "$SHOT"
        else
            run "$PYTHON" dataset/prepare_few_shot.py --check-only \
                --dataset "$TRAIN_DATASET" --data_root "$TRAIN_ROOT"
        fi
        train_model "$SHOT" "$SAVE_PATH" ;;
    test)
        for name in "${datasets[@]}"; do
            run "$PYTHON" dataset/prepare_few_shot.py --check-only --dataset "$name" \
                --data_root "${TEST_ROOT:-$DATA_DIR/$name}"
            test_model "$SAVE_PATH" "$name"
        done ;;
esac
