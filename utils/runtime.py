"""训练与测试共用的模型配置、设备及日志。"""

import logging
import random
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
    return torch.load(path, map_location="cpu", weights_only=True)
