from typing import Dict
import torch
import torch.nn as nn
from .vit_model import ViT_Backbone
from .dendritic_layer import DendriticClassifier


class DVT(nn.Module):
    """
    Dendritic Learning-Incorporated Vision Transformer (DVT).

    Combines a Locality Self-Attention Vision Transformer backbone with a
    biologically inspired Dendritic Neural Network classifier.
    """

    def __init__(
        self,
        image_size: int = 32,
        patch_size: int = 4,
        num_classes: int = 10,
        dim: int = 128,
        depth: int = 6,
        heads: int = 8,
        mlp_dim: int = 256,
        channels: int = 3,
        dim_head: int = 32,
        dropout: float = 0.1,
        emb_dropout: float = 0.1,
        num_branches: int = 16,
    ):
        super().__init__()
        self.config = {
            "image_size": image_size,
            "patch_size": patch_size,
            "num_classes": num_classes,
            "dim": dim,
            "depth": depth,
            "heads": heads,
            "mlp_dim": mlp_dim,
            "channels": channels,
            "dim_head": dim_head,
            "dropout": dropout,
            "emb_dropout": emb_dropout,
            "num_branches": num_branches,
        }

        self.vit_backbone = ViT_Backbone(
            image_size=image_size,
            patch_size=patch_size,
            dim=dim,
            depth=depth,
            heads=heads,
            mlp_dim=mlp_dim,
            channels=channels,
            dim_head=dim_head,
            dropout=dropout,
            emb_dropout=emb_dropout,
        )

        self.classifier = DendriticClassifier(
            input_dim=dim,
            num_classes=num_classes,
            num_branches=num_branches,
        )

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        features = self.vit_backbone(img)
        return self.classifier(features)

    def forward_with_explanations(self, img: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Run inference and return logits, dendritic branch activations, and CLS attention."""
        features, last_attn = self.vit_backbone(img, return_attention=True)
        logits, branch_sums = self.classifier(features, return_branch_activations=True)
        return {
            "logits": logits,
            "branch_activations": branch_sums,
            "last_attention": last_attn,
        }

    def get_parameter_breakdown(self) -> Dict[str, int]:
        backbone_params = sum(p.numel() for p in self.vit_backbone.parameters() if p.requires_grad)
        classifier_params = sum(p.numel() for p in self.classifier.parameters() if p.requires_grad)
        return {
            "backbone_params": backbone_params,
            "classifier_params": classifier_params,
            "total_params": backbone_params + classifier_params,
        }


def create_dvt_model(num_classes: int = 10, image_size: int = 32, num_branches: int = 16) -> DVT:
    return DVT(
        image_size=image_size,
        patch_size=4,
        num_classes=num_classes,
        dim=128,
        depth=6,
        heads=8,
        mlp_dim=256,
        num_branches=num_branches,
    )
