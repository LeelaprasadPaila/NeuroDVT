import json
import time
from pathlib import Path
from typing import Dict, Any
import torch
import torch.nn as nn

from models.vit_model import ViT_Backbone
from models.dvt_model import DVT
from utils import count_parameters

BASE_DIR = Path(__file__).resolve().parent


class MLPClassifier(nn.Module):
    """Standard two-layer MLP classifier head for ViT baseline comparison."""

    def __init__(self, input_dim: int, num_classes: int, hidden_dim: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class StandardViT(nn.Module):
    """Baseline Vision Transformer using the same LSA backbone with a standard MLP head."""

    def __init__(self, image_size: int = 32, num_classes: int = 10, dim_head: int = 32):
        super().__init__()
        self.backbone = ViT_Backbone(
            image_size=image_size,
            patch_size=4,
            dim=128,
            depth=6,
            heads=8,
            mlp_dim=256,
            dim_head=dim_head,
        )
        self.classifier = MLPClassifier(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.backbone(x))


def measure_latency_ms(model: nn.Module, dummy_input: torch.Tensor, warmup: int = 10, runs: int = 50) -> float:
    model.eval()
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(dummy_input)
        start = time.perf_counter()
        for _ in range(runs):
            _ = model(dummy_input)
        elapsed = time.perf_counter() - start
    return round((elapsed / runs) * 1000.0, 2)


def run_ablation(save_json: bool = True) -> Dict[str, Any]:
    print("Running NeuroDVT Ablation Study: Dendritic Classifier vs. Standard MLP")
    print("-" * 64)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dvt_model = DVT(num_classes=10).to(device)
    vit_mlp_model = StandardViT(num_classes=10).to(device)

    dvt_breakdown = dvt_model.get_parameter_breakdown()
    vit_backbone_params = count_parameters(vit_mlp_model.backbone)
    vit_head_params = count_parameters(vit_mlp_model.classifier)
    vit_total_params = count_parameters(vit_mlp_model)

    head_saving_pct = round(
        (vit_head_params - dvt_breakdown["classifier_params"]) / vit_head_params * 100.0, 2
    )
    total_saving_pct = round(
        (vit_total_params - dvt_breakdown["total_params"]) / vit_total_params * 100.0, 2
    )

    dummy_input = torch.randn(1, 3, 32, 32, device=device)
    dvt_latency = measure_latency_ms(dvt_model, dummy_input)
    vit_latency = measure_latency_ms(vit_mlp_model, dummy_input)

    # Branch sensitivity sweep
    branch_sweep = []
    for branches in (4, 8, 16, 32):
        candidate = DVT(num_classes=10, num_branches=branches).to(device)
        bd = candidate.get_parameter_breakdown()
        branch_sweep.append({
            "num_branches": branches,
            "classifier_params": bd["classifier_params"],
            "total_params": bd["total_params"],
            "latency_ms": measure_latency_ms(candidate, dummy_input, warmup=5, runs=25),
        })

    results = {
        "device": str(device),
        "dvt": {
            "backbone_params": dvt_breakdown["backbone_params"],
            "classifier_params": dvt_breakdown["classifier_params"],
            "total_params": dvt_breakdown["total_params"],
            "latency_ms": dvt_latency,
        },
        "vit_mlp": {
            "backbone_params": vit_backbone_params,
            "classifier_params": vit_head_params,
            "total_params": vit_total_params,
            "latency_ms": vit_latency,
        },
        "classifier_param_reduction_pct": head_saving_pct,
        "total_param_reduction_pct": total_saving_pct,
        "branch_sweep": branch_sweep,
    }

    print(f"DVT (Dendritic) Total Params : {dvt_breakdown['total_params']:,} (Head: {dvt_breakdown['classifier_params']:,})")
    print(f"ViT (MLP-512)   Total Params : {vit_total_params:,} (Head: {vit_head_params:,})")
    print(f"Classifier Head Saving       : {head_saving_pct:.2f}%")
    print(f"Total Model Saving           : {total_saving_pct:.2f}%")
    print(f"DVT Latency ({device})       : {dvt_latency:.2f} ms")
    print(f"ViT Latency ({device})       : {vit_latency:.2f} ms")
    print("-" * 64)

    if save_json:
        ckpt_dir = BASE_DIR / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        out_path = ckpt_dir / "ablation_results.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"Ablation results saved to {out_path}")

    return results


if __name__ == "__main__":
    run_ablation()
