import json
import os
import random
from pathlib import Path
from typing import Dict
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_parameters(model: nn.Module) -> int:
    """Count the number of trainable parameters in a PyTorch model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def plot_training_curves(
    history_path: str | Path = BASE_DIR / "checkpoints" / "history.json",
    output_path: str | Path = BASE_DIR / "checkpoints" / "learning_curves.png",
) -> None:
    history_file = Path(history_path)
    if not history_file.exists():
        print(f"No history found at {history_file}")
        return

    with open(history_file, "r", encoding="utf-8") as f:
        history = json.load(f)

    epochs = range(1, len(history["train_loss"]) + 1)

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, history["train_loss"], label="Training Loss", color="#1e40af")
    if "val_loss" in history and history["val_loss"]:
        plt.plot(epochs, history["val_loss"], label="Validation Loss", color="#64748b", linestyle="--")
    plt.title("Loss Convergence")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(alpha=0.2)

    plt.subplot(1, 2, 2)
    plt.plot(epochs, history["test_acc"], label="Validation Accuracy", color="#0f766e")
    plt.title("Validation Accuracy")
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy (%)")
    plt.legend()
    plt.grid(alpha=0.2)

    plt.tight_layout()
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_file, dpi=150)
    plt.close()
    print(f"Learning curves saved as {out_file}")


def compare_model_sizes(models_dict: Dict[str, nn.Module]) -> None:
    """Print parameter counts for a dictionary of named models."""
    print("\nParameter Efficiency Comparison:")
    print("-" * 44)
    for name, model in models_dict.items():
        params = count_parameters(model)
        print(f"{name:22}: {params:,} parameters")
    print("-" * 44)
