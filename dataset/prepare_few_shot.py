"""从数据集的 full-shot.jsonl 分类别抽样，只生成索引，不复制图片。"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def read_rows(path):
    with path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if not rows:
        raise ValueError(f"清单为空 {path}")
    return rows


def sample_splits(rows, shots, seed):
    """每个物体类别抽取 K/2 张正常图和 K/2 张异常图。"""
    groups = defaultdict(list)
    seen = set()
    for row in rows:
        image = row["image_path"]
        label = row["label"]
        if image in seen:
            raise ValueError(f"重复图片 {image}")
        if label not in (0, 1) or (label and not row.get("mask_path")):
            raise ValueError(f"标签错误或缺少异常掩码路径 {image}")
        seen.add(image)
        groups[row["class_name"], label].append(row)

    if any(k <= 0 or k % 2 for k in shots):
        raise ValueError("为保证正常和异常数量相等，shot 必须为正偶数")

    # 每组只打乱一次，分别取前 K/2 张，保证单独生成和批量生成结果一致。
    rng = random.Random(seed)
    keys = [(name, label) for name in sorted({r["class_name"] for r in rows}) for label in (0, 1)]
    for key in keys:
        if len(groups[key]) < max(shots) // 2:
            raise ValueError(f"{key} 只有 {len(groups[key])} 张，无法生成 {max(shots)}-shot")
        rng.shuffle(groups[key])

    return {k: [row for key in keys for row in groups[key][:k // 2]] for k in shots}


def check_files(rows, root):
    for row in rows:
        for key in ("image_path", "mask_path") if row["label"] else ("image_path",):
            path = root / row[key]
            if not path.is_file():
                raise FileNotFoundError(f"找不到文件 {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="VisA")
    parser.add_argument("--shots", "--shot", nargs="+", type=int, default=[2, 16, 64])
    parser.add_argument("--seed", type=int, default=111)
    parser.add_argument("--data_root", type=Path, help="若指定，检查图片及掩码是否存在")
    parser.add_argument("--check-only", action="store_true", help="仅检查完整清单，不抽样")
    parser.add_argument("--dry-run", action="store_true", help="只预览抽样数量，不写文件")
    args = parser.parse_args()

    folder = Path(__file__).resolve().parent / "metadata" / args.dataset
    source = folder / "full-shot.jsonl"
    try:
        rows = read_rows(source)
        if args.check_only:
            if args.data_root:
                check_files(rows, args.data_root)
            print(f"{source}  共 {len(rows)} 张")
            return

        splits = sample_splits(rows, args.shots, args.seed)
        if args.data_root:
            check_files(splits[max(splits)], args.data_root)

        # 全部检查通过再写入，避免混用不同种子或覆盖手工制作的清单。
        pending = {}
        for k, selected in splits.items():
            path = folder / f"{k}-shot.jsonl"
            if path.exists():
                if read_rows(path) != selected:
                    raise ValueError(f"{path} 与 seed={args.seed} 的抽样不同，已保留原文件。"
                                     "请使用原种子，或先备份并移走原清单，再换新权重目录训练。")
            else:
                pending[path] = selected
            print(f"{path.name}  共 {len(selected)} 张，每类正常和异常各 {k // 2} 张，seed={args.seed}")

        if not args.dry_run:
            for path, selected in pending.items():
                with path.open("x", encoding="utf-8") as f:
                    for row in selected:
                        print(json.dumps(row, ensure_ascii=False), file=f)
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
