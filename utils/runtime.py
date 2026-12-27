"""训练与测试共用的模型配置、设备及日志。"""

import logging
import pickle
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from backbone.clip import create_model
from model import AACLIP


def add_common_args(parser):
    parser.add_argument("--model_name", default="ViT-L-14-336")
    parser.add_argument("--img_size", type=int, default=518)
    parser.add_argument("--text_adapt_until", type=int, default=3)
    parser.add_argument("--image_adapt_until", type=int, default=6)
    parser.add_argument("--text_adapt_weight", type=float, default=0.1)
    parser.add_argument("--image_adapt_weight", type=float, default=0.1)
    parser.add_argument("--relu", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=111)
    parser.add_argument("--data_root", type=Path, help="Root for image_path and mask_path in the dataset JSONL")
    parser.add_argument("--save_path", type=Path, default=Path("ckpt/baseline"))


def setup_run(args, log_name):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    args.save_path.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        handlers=[logging.StreamHandler(), logging.FileHandler(args.save_path / log_name, encoding="utf-8")],
        level=logging.INFO, format="%(asctime)s %(message)s",
    )
    logging.info("%s", args)
    return torch.device(args.device)


def model_config(args):
    return {key: getattr(args, key) for key in (
        "model_name", "img_size", "text_adapt_until", "image_adapt_until",
        "text_adapt_weight", "image_adapt_weight", "relu",
    )}


def build_model(args, device):
    backbone = create_model(
        model_name=args.model_name, img_size=args.img_size, device=device,
        pretrained="openai", require_pretrained=True,
    )
    return AACLIP(
        backbone=backbone,
        text_adapter_depth=args.text_adapt_until,
        image_adapter_depth=args.image_adapt_until,
        text_adapter_weight=args.text_adapt_weight,
        image_adapter_weight=args.image_adapt_weight,
        relu=args.relu,
    ).to(device)


def load_checkpoint(path):
    """兼容旧的 MultiStepLR 断点，始终使用受限加载器。"""
    if hasattr(torch.serialization, "safe_globals"):
        with torch.serialization.safe_globals([Counter]):
            return torch.load(path, map_location="cpu", weights_only=True)

    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError as error:
        if "Unsupported class collections.Counter" not in str(error):
            raise

    # 旧版 PyTorch 没有 safe_globals，仅在重试期间允许这一种类型。
    from torch import _weights_only_unpickler

    allowed = _weights_only_unpickler._get_allowed_globals()
    key = "collections.Counter"
    if key in allowed:
        return torch.load(path, map_location="cpu", weights_only=True)
    allowed[key] = Counter
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    finally:
        del allowed[key]
