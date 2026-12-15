import io
import sys
from pathlib import Path
from PIL import Image
import torch
from fastapi.testclient import TestClient

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from models.dvt_model import create_dvt_model
from backend import app


def test_dvt_forward_shapes():
    model = create_dvt_model(num_classes=10, image_size=32, num_branches=16)
    x = torch.randn(2, 3, 32, 32)
    logits = model(x)
    assert logits.shape == (2, 10)

    explained = model.forward_with_explanations(x)
    assert explained["logits"].shape == (2, 10)
    assert explained["branch_activations"].shape == (2, 10, 16)
    assert explained["last_attention"].shape == (2, 8, 65, 65)


def test_dvt_dynamic_image_size_mask():
    model = create_dvt_model(num_classes=10, image_size=64, num_branches=8)
    x = torch.randn(1, 3, 64, 64)
    logits = model(x)
    assert logits.shape == (1, 10)


def test_api_health_and_metadata():
    client = TestClient(app)

    health_res = client.get("/health")
    assert health_res.status_code == 200
    assert health_res.json()["status"] == "healthy"

    info_res = client.get("/model-info")
    assert info_res.status_code == 200
    info = info_res.json()
    assert len(info["classes"]) == 10
    assert info["parameters"]["total_params"] > 0

    ablation_res = client.get("/ablation")
    assert ablation_res.status_code == 200
    assert ablation_res.json()["classifier_param_reduction_pct"] > 0


def test_api_predict_validation_and_inference():
    client = TestClient(app)

    # Invalid file type
    bad_res = client.post(
        "/predict",
        files={"file": ("notes.txt", b"not an image", "text/plain")},
    )
    assert bad_res.status_code == 400

    # Valid PNG upload
    img = Image.new("RGB", (64, 64), color=(32, 96, 160))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)

    ok_res = client.post(
        "/predict",
        files={"file": ("sample.png", buf.getvalue(), "image/png")},
    )
    assert ok_res.status_code == 200
    payload = ok_res.json()
    assert payload["class"] in [
        "Airplane", "Automobile", "Bird", "Cat", "Deer",
        "Dog", "Frog", "Horse", "Ship", "Truck",
    ]
    assert len(payload["probabilities"]) == 10
    assert len(payload["dendritic_branch_activations"]) == 16
    assert payload["latency_ms"] >= 0
