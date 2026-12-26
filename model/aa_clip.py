# 完整模型
import torch
import torch.nn as nn
import torch.nn.functional as F

from .adapter_modules import ResidualAdapter, ProjectionHead

class AACLIP(nn.Module):

    def __init__(
        self,
        backbone: nn.Module,
        text_adapter_depth: int = 3,
        image_adapter_depth: int = 6,
        text_adapter_weight: float = 0.1,
        image_adapter_weight: float = 0.1,
        feature_layers: tuple = (6, 12, 18, 24),
        relu: bool = True,
    ):
        super().__init__()
        self.clipmodel = backbone
        self.image_encoder = backbone.visual
        self.text_adapter_depth = text_adapter_depth
        self.image_adapter_depth = image_adapter_depth
        self.text_weight = text_adapter_weight
        self.image_weight = image_adapter_weight
        self.feature_layers = feature_layers

        layer_adapters = nn.ModuleList(
            [ResidualAdapter(1024, residual_weight=self.image_weight) for _ in range(image_adapter_depth)]
        )
        seg_proj = nn.ModuleList(
            [ProjectionHead(1024, 768, relu) for _ in range(len(feature_layers))]
        )
        det_proj = ProjectionHead(1024, 768, relu)
        self.image_adapter = nn.ModuleDict(
            {
                "layer_adapters": layer_adapters,
                "seg_proj": seg_proj,
                "det_proj": det_proj,
            }
        )

        self.text_adapter = nn.ModuleList(
            [ResidualAdapter(768, residual_weight=self.text_weight) for _ in range(text_adapter_depth)]
            + [ProjectionHead(768, 768, relu=True)]
        )
        self._init_weights()
        self._freeze_clip()

    def _init_weights(self):
        for p in self.image_adapter.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        for p in self.text_adapter.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def _freeze_clip(self):
        self.clipmodel.requires_grad_(False)
        self.clipmodel.eval()

    def set_training_stage(self, stage: int):
        if stage not in (1, 2):
            raise ValueError("stage must be 1 or 2")

        self._freeze_clip()
        self.text_adapter.requires_grad_(stage == 1)
        self.image_adapter.requires_grad_(stage == 2)

    def encode_text(self, tokens: torch.Tensor):
        cast_dtype = self.clipmodel.transformer.get_cast_dtype()
        x = self.clipmodel.token_embedding(tokens).to(cast_dtype)

        x = x + self.clipmodel.positional_embedding.to(cast_dtype)
        x = x.permute(1, 0, 2)

        for i, block in enumerate(self.clipmodel.transformer.resblocks):
            x, _ = block(
                x, attn_mask = self.clipmodel.attn_mask
            )
            if i < self.text_adapter_depth:
                x = self.text_adapter[i](x)

        x = x.permute(1, 0, 2)
        x = self.clipmodel.ln_final(x)
        x = self.text_adapter[-1](x[torch.arange(x.shape[0]), tokens.argmax(dim=-1)])

        return x


    def _embed_image(self, images):
        """
        图像嵌入
        """

        x = self.image_encoder.conv1(images)
        x = x.flatten(2).transpose(1, 2)
        cls_token = (
            self.image_encoder.class_embedding.to(x).view(1, 1, -1).expand(x.size(0), 1, -1)
        )

        # 添加CLS token
        x = torch.cat([cls_token, x], dim=1)

        # 加入位置编码
        x = x + self.image_encoder.positional_embedding.to(x.dtype)
        x = self.image_encoder.ln_pre(x)
        return x.transpose(0, 1)

    def _extract_visual_features(self, tokens: torch.Tensor) -> list[torch.Tensor]:
        """
        提取视觉特征
        """
        x = tokens
        features = []

        for i, block in enumerate(self.image_encoder.transformer.resblocks, start=1):

            x, _ = block(x, attn_mask=None)
            if i <= self.image_adapter_depth:
                x = self.image_adapter["layer_adapters"][i-1](x)

            if i in self.feature_layers:
                patch_tokens = x[1:].transpose(0, 1)
                features.append(patch_tokens)

        return features

    def _project_visual_features(self, features: list[torch.Tensor]) -> tuple[list[torch.Tensor], torch.Tensor]:
        """
        将视觉特征投影到CLIP的特征空间
        """
        features = [self.image_encoder.ln_post(feat) for feat in features]
        patch_features = [F.normalize(p(f), dim=-1) for p, f in zip(self.image_adapter["seg_proj"], features, strict=True)]

        det_features = self.image_adapter["det_proj"](features[-1]) # 只有最后一层视觉特征参与图像级检测
        image_features = F.normalize(det_features, dim=-1).mean(dim=1)

        return patch_features, image_features
        

    def encode_image(self, images: torch.Tensor):
        tokens = self._embed_image(images)
        features = self._extract_visual_features(tokens)

        return self._project_visual_features(features)



    def forward(self, images: torch.Tensor):
        return self.encode_image(images)