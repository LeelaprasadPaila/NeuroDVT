import io
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
import torch
from torchvision import transforms

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from dataset_loader import CIFAR10_CLASSES
from models.dvt_model import create_dvt_model
from ablation_study import StandardViT
from utils import count_parameters

MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "5")) * 1024 * 1024
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/webp", "image/bmp"}
MODEL_PATH = Path(os.getenv("MODEL_WEIGHTS_PATH", str(BASE_DIR / "checkpoints" / "best_model.pth")))
RELOAD_TOKEN = os.getenv("RELOAD_TOKEN", "")

raw_origins = os.getenv(
    "ALLOWED_ORIGINS",
    "http://localhost:5173,http://127.0.0.1:5173,https://leelaprasadpaila.github.io",
)
ALLOWED_ORIGINS: List[str] = [o.strip() for o in raw_origins.split(",") if o.strip()]

app = FastAPI(
    title="NeuroDVT Inference & Analytics API",
    description="Bio-Inspired Dendritic Learning-Incorporated Vision Transformer (DVT) REST API",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
num_classes = len(CIFAR10_CLASSES)
model = create_dvt_model(num_classes=num_classes).to(device)
weights_loaded = False


def load_model_weights() -> bool:
    global weights_loaded
    if MODEL_PATH.exists():
        state_dict = torch.load(MODEL_PATH, map_location=device, weights_only=True)
        model.load_state_dict(state_dict)
        model.eval()
        weights_loaded = True
        return True
    model.eval()
    weights_loaded = False
    return False


load_model_weights()

transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
])

# Reference benchmark data documented in Report.md (Zhang et al., 2024 / internal CIFAR-10 protocol)
REFERENCE_CONVERGENCE = [
    {"epoch": 1, "train_loss": 2.10, "val_loss": 1.98, "val_acc": 22.1},
    {"epoch": 20, "train_loss": 1.20, "val_loss": 1.32, "val_acc": 54.0},
    {"epoch": 40, "train_loss": 0.80, "val_loss": 0.91, "val_acc": 72.4},
    {"epoch": 60, "train_loss": 0.50, "val_loss": 0.62, "val_acc": 84.1},
    {"epoch": 80, "train_loss": 0.35, "val_loss": 0.46, "val_acc": 89.2},
    {"epoch": 100, "train_loss": 0.28, "val_loss": 0.39, "val_acc": 91.5},
]

REFERENCE_BENCHMARKS = [
    {"model": "ResNet-50", "params_millions": 23.5, "cifar10_acc": 93.4, "classifier_type": "Linear FC"},
    {"model": "Standard ViT", "params_millions": 12.1, "cifar10_acc": 88.2, "classifier_type": "Dense MLP"},
    {"model": "NeuroDVT (Ours)", "params_millions": 8.4, "cifar10_acc": 91.5, "classifier_type": "Dendritic (Synapse-Branch-Soma)"},
]


@app.get("/")
def root() -> Dict[str, Any]:
    return {
        "service": "NeuroDVT API",
        "version": "2.0.0",
        "status": "online",
        "docs": "/docs",
    }


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "healthy",
        "device": str(device),
        "pytorch_version": torch.__version__,
        "weights_loaded": weights_loaded,
        "weights_mode": "trained_checkpoint" if weights_loaded else "untrained_architecture_demo",
        "model_path": str(MODEL_PATH.name),
    }


@app.get("/model-info")
def model_info() -> Dict[str, Any]:
    breakdown = model.get_parameter_breakdown()
    return {
        "architecture": "Dendritic Vision Transformer (DVT)",
        "config": model.config,
        "classes": CIFAR10_CLASSES,
        "parameters": breakdown,
        "weights_loaded": weights_loaded,
        "reference_benchmarks": REFERENCE_BENCHMARKS,
    }


@app.get("/metrics")
def get_metrics() -> Dict[str, Any]:
    history_file = BASE_DIR / "checkpoints" / "history.json"
    eval_file = BASE_DIR / "checkpoints" / "evaluation_metrics.json"

    history_data: Optional[Dict[str, Any]] = None
    eval_data: Optional[Dict[str, Any]] = None

    if history_file.exists():
        with open(history_file, "r", encoding="utf-8") as f:
            history_data = json.load(f)

    if eval_file.exists():
        with open(eval_file, "r", encoding="utf-8") as f:
            eval_data = json.load(f)

    if history_data:
        convergence = [
            {
                "epoch": i + 1,
                "train_loss": history_data["train_loss"][i],
                "val_loss": history_data.get("val_loss", [None] * len(history_data["train_loss"]))[i],
                "val_acc": history_data["test_acc"][i],
            }
            for i in range(len(history_data["train_loss"]))
        ]
        source = "checkpoint_logs"
    else:
        convergence = REFERENCE_CONVERGENCE
        source = "reference_report_sample"

    return {
        "source": source,
        "is_reference_sample": history_data is None,
        "dataset": "CIFAR-10",
        "convergence": convergence,
        "evaluation": eval_data,
        "hyperparameters": {
            "optimizer": "AdamW",
            "learning_rate": 0.003,
            "weight_decay": 0.05,
            "scheduler": "CosineAnnealingLR",
            "gradient_clip_max_norm": 1.0,
            "epochs": 100,
            "batch_size": 64,
            "patch_size": 4,
            "dendritic_branches": model.config["num_branches"],
        },
    }


@app.get("/ablation")
def get_ablation() -> Dict[str, Any]:
    ablation_file = BASE_DIR / "checkpoints" / "ablation_results.json"
    if ablation_file.exists():
        with open(ablation_file, "r", encoding="utf-8") as f:
            data = json.load(f)
            data["source"] = "saved_ablation_artifact"
            return data

    # Compute exact live PyTorch parameter counts without heavy warmup loops
    dvt_bd = model.get_parameter_breakdown()
    vit_mlp = StandardViT(num_classes=num_classes)
    vit_backbone = count_parameters(vit_mlp.backbone)
    vit_head = count_parameters(vit_mlp.classifier)
    vit_total = count_parameters(vit_mlp)

    head_saving = round((vit_head - dvt_bd["classifier_params"]) / vit_head * 100.0, 2)
    total_saving = round((vit_total - dvt_bd["total_params"]) / vit_total * 100.0, 2)

    branch_sweep = []
    for branches in (4, 8, 16, 32):
        cand = create_dvt_model(num_classes=num_classes, num_branches=branches)
        cbd = cand.get_parameter_breakdown()
        branch_sweep.append({
            "num_branches": branches,
            "classifier_params": cbd["classifier_params"],
            "total_params": cbd["total_params"],
        })

    return {
        "source": "live_pytorch_inspection",
        "device": str(device),
        "dvt": {
            **dvt_bd,
        },
        "vit_mlp": {
            "backbone_params": vit_backbone,
            "classifier_params": vit_head,
            "total_params": vit_total,
        },
        "classifier_param_reduction_pct": head_saving,
        "total_param_reduction_pct": total_saving,
        "branch_sweep": branch_sweep,
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> Dict[str, Any]:
    if file.content_type and file.content_type.lower() not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{file.content_type}'. Upload JPG, PNG, WEBP, or BMP.",
        )

    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds maximum allowed size of {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
        )

    try:
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail="Invalid or corrupted image file.") from exc

    orig_width, orig_height = image.size
    image_tensor = transform(image).unsqueeze(0).to(device)

    start_time = time.perf_counter()
    with torch.no_grad():
        explained = model.forward_with_explanations(image_tensor)
        logits = explained["logits"][0]
        probabilities = torch.nn.functional.softmax(logits, dim=0)
        confidence, predicted = torch.max(probabilities, 0)

        pred_idx = int(predicted.item())
        branch_acts = explained["branch_activations"][0, pred_idx].detach().cpu().tolist()
    latency_ms = round((time.perf_counter() - start_time) * 1000.0, 2)

    probs_list = [
        {
            "class": CIFAR10_CLASSES[idx],
            "probability": round(float(probabilities[idx].item()) * 100.0, 2),
        }
        for idx in range(num_classes)
    ]
    probs_list.sort(key=lambda item: item["probability"], reverse=True)

    confidence_pct = round(float(confidence.item()) * 100.0, 2)

    return {
        "class": CIFAR10_CLASSES[pred_idx],
        "confidence": confidence_pct,
        "is_uncertain": confidence_pct < 50.0,
        "latency_ms": latency_ms,
        "weights_loaded": weights_loaded,
        "input_resolution": {"width": orig_width, "height": orig_height, "model_input": "32x32"},
        "probabilities": probs_list,
        "dendritic_branch_activations": [round(float(v), 3) for v in branch_acts],
    }


@app.post("/reload")
async def reload_model(x_reload_token: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    if RELOAD_TOKEN and x_reload_token != RELOAD_TOKEN:
        raise HTTPException(status_code=401, detail="Invalid or missing reload token.")
    if not RELOAD_TOKEN:
        raise HTTPException(
            status_code=403,
            detail="Model reload endpoint is disabled unless RELOAD_TOKEN is configured.",
        )

    loaded = load_model_weights()
    if not loaded:
        raise HTTPException(status_code=404, detail=f"Checkpoint not found at {MODEL_PATH}")

    return {"status": "Model reloaded successfully", "weights_loaded": True}


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)
