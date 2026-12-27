"""按类别评估 AA-CLIP 的异常检测和定位结果。"""

import argparse
import csv
import logging
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import DOMAINS, get_dataset
from utils.runtime import add_common_args, build_model, load_checkpoint, model_config, setup_run
from utils.similarity import calculate_similarity_map, compute_image_similarity
from utils.text_anchor import build_dataset_anchors


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--dataset", default="MVTec")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--visualize", action="store_true")
    parser.add_argument("--epoch", type=int, help="只评估指定轮次，默认评估所有已保存的轮次")
    return parser.parse_args(argv)


def checkpoints(save_path, epoch):
    if epoch is not None:
        files = [save_path / f"image_adapter_{epoch}.pth"]
    else:
        files = sorted(
            (p for p in save_path.glob("image_adapter_*.pth") if p.stem.split("_")[-1].isdigit()),
            key=lambda path: int(path.stem.split("_")[-1]),
        )
    if not files:
        files = [save_path / "image_adapter.pth"]
    if epoch is not None and not files[0].exists():
        latest = save_path / "image_adapter.pth"
        if latest.exists() and load_checkpoint(latest)["epoch"] == epoch:
            files = [latest]
    if not files[0].is_file():
        raise FileNotFoundError(f"No image adapter checkpoint at {files[0]}")
    return files


@torch.no_grad()
def get_predictions(model, anchors, loader, device, img_size, domain):
    masks, labels, maps, scores, names = [], [], [], [], []
    for batch in tqdm(loader, desc=loader.dataset.class_name, leave=False):
        patches, image_features = model(batch["image"].to(device))
        logits = compute_image_similarity(image_features, anchors)
        scores.append(((logits[:, 1] + 1) / 2).cpu().numpy())

        # 各层先独立做高斯平滑及上采样，再相加。
        heatmap = sum(
            calculate_similarity_map(layer, anchors, img_size, test=True, domain=domain)
            for layer in patches
        )
        maps.append(heatmap[:, 0].cpu().numpy())
        masks.append(batch["mask"][:, 0].bool().numpy())
        labels.append(batch["label"].numpy())
        names.extend(batch["file_name"])
    if not maps:
        raise ValueError(f"No samples for {loader.dataset.class_name} in metadata")
    return np.concatenate(masks), np.concatenate(labels), np.concatenate(maps), np.concatenate(scores), names


def normalize(scores):
    low, high = scores.min(), scores.max()
    if high == low:
        return np.zeros_like(scores)
    return (scores - low) / (high - low)


def metrics_eval(masks, labels, maps, scores, domain):
    # 与官方一致，在同一类别的所有图像和像素上统一归一化，再取每张图的峰值。
    if maps.max() != 1:
        maps = normalize(maps)
    if scores.max() != 1:
        scores = normalize(scores)

    peak = maps.max(axis=(1, 2))
    image_scores = peak if domain == "Medical" else 0.5 * peak + 0.5 * scores

    def metrics(target, prediction):
        target, prediction = target.ravel(), prediction.ravel()
        # 纯异常的息肉数据集没有可比较的正常图像。
        if target.min() == target.max():
            return np.nan, np.nan
        return 100 * roc_auc_score(target, prediction), 100 * average_precision_score(target, prediction)

    pixel_auc, pixel_ap = metrics(masks, maps)
    image_auc, image_ap = metrics(labels, image_scores)
    return {"pixel AUC": pixel_auc, "pixel AP": pixel_ap, "image AUC": image_auc, "image AP": image_ap}


def visualize(data_root, names, masks, maps, output):
    output.mkdir(parents=True, exist_ok=True)
    for i, (name, mask, heatmap) in enumerate(zip(names, masks, maps, strict=True)):
        with Image.open(Path(data_root) / name) as image:
            rgb = image.convert("RGB").resize(mask.shape[::-1])
        truth = Image.fromarray(mask.astype(np.uint8) * 255).convert("RGB")
        colors = ImageOps.colorize(Image.fromarray((heatmap * 255).astype(np.uint8)), "blue", "red", "yellow")
        overlay = Image.blend(rgb, colors, 0.5)
        row = Image.new("RGB", (rgb.width * 3, rgb.height))
        for j, panel in enumerate((rgb, truth, overlay)):
            row.paste(panel, (j * rgb.width, 0))
        row.save(output / f"{i:05d}_{Path(name).stem}.png")


def evaluate(model, anchors, datasets, args, device, epoch):
    domain = DOMAINS[args.dataset]
    rows = []
    for name, dataset in datasets.items():
        loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.num_workers,
                            shuffle=False, pin_memory=device.type == "cuda")
        masks, labels, maps, scores, names = get_predictions(
            model, anchors[name], loader, device, args.img_size, domain
        )
        result = metrics_eval(masks, labels, maps, scores, domain)
        rows.append({"class name": name, **result})
        logging.info("%s %s", name, result)
        if args.visualize:
            output = args.save_path / "visualization" / args.dataset / f"epoch_{epoch}" / name
            visualize(dataset.data_path, names, masks, normalize(maps), output)
        del masks, maps

    averages = {}
    if not rows:
        raise ValueError(f"No classes found for {args.dataset}")
    for key in ("pixel AUC", "pixel AP", "image AUC", "image AP"):
        values = [row[key] for row in rows if np.isfinite(row[key])]
        averages[key] = float(np.mean(values)) if values else np.nan
    rows.append({"class name": "Average", **averages})
    path = args.save_path / f"{args.dataset}_epoch_{epoch}.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    logging.info("Epoch %d average (%%): %s -> %s", epoch, averages, path)


def main(argv=None):
    args = parse_args(argv)
    files = checkpoints(args.save_path, args.epoch)
    first = load_checkpoint(files[0])
    # 新权重记录了模型配置。旧版官方权重仍使用命令行参数。
    for key, value in first.get("config", {}).items():
        if key in model_config(args):
            setattr(args, key, value)
    device = setup_run(args, "test.log")
    text_path = args.save_path / "text_adapter.pth"
    text_epoch = first.get("text_epoch")
    use_text = text_path.exists() if text_epoch is None else text_epoch > 0
    if use_text and not text_path.is_file():
        raise FileNotFoundError(f"Missing trained text adapter: {text_path}")
    model = build_model(args, device).eval()
    if use_text:
        state = load_checkpoint(text_path)
        if text_epoch is not None and state["epoch"] != text_epoch:
            raise ValueError("Text and image adapters are from different training stages")
        if state.get("config", model_config(args)) != model_config(args):
            raise ValueError(f"Incompatible model configuration in {text_path}")
        model.text_adapter.load_state_dict(state["text_adapter"])
    datasets = get_dataset(args.dataset, args.img_size, None, stage="test", data_root=args.data_root)
    with torch.no_grad():
        anchors = build_dataset_anchors(model if use_text else model.clipmodel, args.dataset, device)
    for index, path in enumerate(files):
        state = first if index == 0 else load_checkpoint(path)
        if state.get("config", model_config(args)) != model_config(args) or state.get("text_epoch") != text_epoch:
            raise ValueError(f"Incompatible checkpoint: {path}")
        model.image_adapter.load_state_dict(state["image_adapter"])
        evaluate(model, anchors, datasets, args, device, state["epoch"])


if __name__ == "__main__":
    main()
