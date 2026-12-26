"""正常和异常文本锚点，始终按 [正常, 异常] 排列。"""

import torch
import torch.nn.functional as F

from backbone.tokenizer import tokenize
from dataset.constants import CLASS_NAMES, PROMPTS, REAL_NAMES


def _build_prompts(dataset_name: str, class_name: str) -> tuple[list[str], list[str]]:
    real_name = "object" if class_name == "object" else REAL_NAMES[dataset_name][class_name]

    def expand(states):
        return [
            template.format(state.format(real_name))
            for state in states
            for template in PROMPTS["prompt_templates"]
        ]

    return expand(PROMPTS["prompt_normal"]), expand(PROMPTS["prompt_abnormal"])


def _encode_prompts(model, prompts: list[str], device: torch.device) -> torch.Tensor:
    embeddings = model.encode_text(tokenize(prompts).to(device))
    embeddings = F.normalize(embeddings, dim=-1)
    return F.normalize(embeddings.mean(dim=0), dim=-1)


def build_class_anchors(model, dataset_name: str, class_name: str, device: torch.device):
    """生成 [D, 2] 锚点。第一阶段需要保留文本侧的计算图。"""
    groups = _build_prompts(dataset_name, class_name)
    return torch.stack([_encode_prompts(model, group, device) for group in groups], dim=1)


def build_dataset_anchors(model, dataset_name: str, device: torch.device) -> dict[str, torch.Tensor]:
    return {
        name: build_class_anchors(model, dataset_name, name, device)
        for name in CLASS_NAMES[dataset_name]
    }
