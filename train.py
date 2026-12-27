"""AA-CLIP 两阶段训练。"""

import argparse
import logging
from collections import Counter
from copy import deepcopy

import torch
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import MultiStepLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import get_dataset
from utils.losses import disentangle_loss, segmentation_loss
from utils.runtime import add_common_args, build_model, load_checkpoint, model_config, setup_run
from utils.similarity import calculate_similarity_map, compute_image_similarity
from utils.text_anchor import build_class_anchors, build_dataset_anchors


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--dataset", default="VisA")
    parser.add_argument("--training_mode", choices=["few_shot", "full_shot"], default="full_shot")
    parser.add_argument("--shot", type=int, default=32)
    parser.add_argument("--text_batch_size", type=int, default=16)
    parser.add_argument("--image_batch_size", type=int, default=2)
    parser.add_argument("--text_epoch", type=int, default=5, help="0 使用原始 CLIP 文本编码器")
    parser.add_argument("--image_epoch", type=int, default=20)
    parser.add_argument("--text_lr", type=float, default=1e-5)
    parser.add_argument("--image_lr", type=float, default=5e-4)
    parser.add_argument("--text_norm_weight", type=float, default=0.1)
    parser.add_argument("--surgery_until_layer", type=int, default=20)
    args = parser.parse_args(argv)
    if min(args.text_epoch, args.image_epoch) < 0:
        parser.error("epoch counts must be non-negative")
    return args


def training_config(args):
    return {
        "dataset": args.dataset,
        "training_mode": args.training_mode,
        "shot": args.shot if args.training_mode == "few_shot" else None,
        "surgery_until_layer": args.surgery_until_layer,
        "text_norm_weight": args.text_norm_weight,
    }


def check_resume(args):
    """先检查两份断点，避免延长阶段一时覆盖既有阶段二所依赖的文本权重。"""
    for stage in ("text", "image"):
        path = args.save_path / f"{stage}_adapter.pth"
        if not path.exists():
            continue
        state = load_checkpoint(path)
        if (state.get("config", model_config(args)) != model_config(args)
                or state.get("training", training_config(args)) != training_config(args)):
            raise ValueError(f"Settings differ from {path}. Use a new --save_path.")
        if stage == "image":
            text_path = args.save_path / "text_adapter.pth"
            if state.get("text_epoch", args.text_epoch) != args.text_epoch:
                raise ValueError("Text stage changed. Use a new --save_path.")
            if args.text_epoch and load_checkpoint(text_path)["epoch"] != args.text_epoch:
                raise ValueError("Text checkpoint does not match the saved image adapter.")


def restore(args, stage, adapter, optimizer, scheduler=None):
    path = args.save_path / f"{stage}_adapter.pth"
    if not path.exists():
        return 0
    state = load_checkpoint(path)
    adapter.load_state_dict(state[f"{stage}_adapter"])
    optimizer.load_state_dict(state[f"{stage}_optimizer"])
    if scheduler is not None and "scheduler" in state:
        schedule = state["scheduler"].copy()
        # MultiStepLR 在运行时需要 Counter 的缺省计数和 elements() 方法。
        schedule["milestones"] = Counter(schedule["milestones"])
        scheduler.load_state_dict(schedule)
    logging.info("Resumed %s after epoch %d", path, state["epoch"])
    return state["epoch"]


def save_checkpoint(args, stage, epoch, adapter, optimizer, scheduler=None):
    state = {
        "epoch": epoch, "config": model_config(args), "text_epoch": args.text_epoch,
        "training": training_config(args),
        f"{stage}_adapter": adapter.state_dict(),
        f"{stage}_optimizer": optimizer.state_dict(),
    }
    if scheduler is not None:
        schedule = scheduler.state_dict()
        # 旧版 PyTorch 的 weights_only 加载器只支持普通字典。
        schedule["milestones"] = dict(schedule["milestones"])
        state["scheduler"] = schedule
        torch.save(state, args.save_path / f"image_adapter_{epoch}.pth")
    path = args.save_path / f"{stage}_adapter.pth"
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


@torch.no_grad()
def extract_stage1_features(model, surgery_visual, images):
    """官方第一阶段仅最后一层损失参与反传，直接提取该层。"""
    last = model.feature_layers[-1]
    _, patches = surgery_visual(images, [last])
    cls, _ = model.clipmodel.encode_image(images, [])
    patches = surgery_visual.ln_post(patches[-1][:, 1:]) @ surgery_visual.proj
    return F.normalize(patches, dim=-1) + F.normalize(cls, dim=-1).unsqueeze(1)


def train_text_adapter(model, loader, args, device):
    """Stage 1：固定视觉参考，用分割和解耦损失更新文本侧。"""
    model.train()
    model.set_training_stage(1)
    optimizer = Adam(model.text_adapter.parameters(), lr=args.text_lr, betas=(0.5, 0.999))
    start = restore(args, "text", model.text_adapter, optimizer)
    if start > args.text_epoch:
        raise ValueError("Saved text epoch exceeds --text_epoch. Check --save_path.")
    if start == args.text_epoch:
        return

    # 只复制视觉侧，避免替换第二阶段所需的原始注意力。
    surgery_visual = deepcopy(model.image_encoder)
    surgery_visual.DAPM_replace(DPAM_layer=args.surgery_until_layer)
    surgery_visual.to(device).requires_grad_(False).eval()

    for epoch in range(start + 1, args.text_epoch + 1):
        total = 0.0
        for batch in tqdm(loader, desc=f"Text {epoch}/{args.text_epoch}"):
            optimizer.zero_grad(set_to_none=True)
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)
            features = extract_stage1_features(model, surgery_visual, images)

            # 同一批次内按类别去重，更新参数后必须重新编码。
            names = batch["class_name"]
            per_class = {
                name: build_class_anchors(model, args.dataset, name, device)
                for name in dict.fromkeys(names)
            }
            anchors = torch.stack([per_class[name] for name in names])
            preds = calculate_similarity_map(features, anchors, args.img_size)
            loss = segmentation_loss(preds, masks) + args.text_norm_weight * disentangle_loss(anchors)
            loss.backward()
            optimizer.step()
            total += loss.item()
        logging.info("Text epoch %d loss %.6f", epoch, total / len(loader))
        save_checkpoint(args, "text", epoch, model.text_adapter, optimizer)


def train_image_adapter(model, loader, args, device):
    """Stage 2：固定文本锚点，联合优化图像分类和多层分割。"""
    model.train()
    model.set_training_stage(2)
    optimizer = Adam(model.image_adapter.parameters(), lr=args.image_lr, betas=(0.5, 0.999))
    scheduler = MultiStepLR(optimizer, milestones=[16000, 32000], gamma=0.5)
    start = restore(args, "image", model.image_adapter, optimizer, scheduler)
    if start >= args.image_epoch:
        logging.info("Image training already reached epoch %d", start)
        return
    with torch.no_grad():
        encoder = model if args.text_epoch else model.clipmodel
        per_class = build_dataset_anchors(encoder, args.dataset, device)

    for epoch in range(start + 1, args.image_epoch + 1):
        total = 0.0
        for batch in tqdm(loader, desc=f"Image {epoch}/{args.image_epoch}"):
            optimizer.zero_grad(set_to_none=True)
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)
            labels = batch["label"].long().to(device)
            anchors = torch.stack([per_class[name] for name in batch["class_name"]])

            patches, image_features = model(images)
            logits = compute_image_similarity(image_features, anchors)
            loss = F.cross_entropy(logits, labels)
            for layer in patches:
                preds = calculate_similarity_map(layer, anchors, args.img_size)
                loss = loss + segmentation_loss(preds, masks)
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += loss.item()
        logging.info("Image epoch %d loss %.6f", epoch, total / len(loader))
        save_checkpoint(args, "image", epoch, model.image_adapter, optimizer, scheduler)


def main(argv=None):
    args = parse_args(argv)
    device = setup_run(args, "train.log")
    check_resume(args)
    text_data, image_data = get_dataset(
        args.dataset, args.img_size, args.training_mode, args.shot, "train", data_root=args.data_root
    )
    model = build_model(args, device)
    kwargs = dict(shuffle=True, num_workers=args.num_workers, pin_memory=device.type == "cuda")
    if args.text_epoch:
        loader = DataLoader(text_data, batch_size=args.text_batch_size, **kwargs)
        train_text_adapter(model, loader, args, device)
    if args.image_epoch:
        loader = DataLoader(image_data, batch_size=args.image_batch_size, **kwargs)
        train_image_adapter(model, loader, args, device)


if __name__ == "__main__":
    main()
