import argparse
import json
from pathlib import Path
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support
import seaborn as sns
import matplotlib.pyplot as plt

from dataset_loader import CIFAR10_CLASSES, get_dataloaders
from models.dvt_model import create_dvt_model

BASE_DIR = Path(__file__).resolve().parent


def evaluate(
    model_path: str | Path = BASE_DIR / "checkpoints" / "best_model.pth",
    dataset_name: str = "cifar10",
    output_dir: str | Path = BASE_DIR / "checkpoints",
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_file = Path(model_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    _, test_loader, num_classes = get_dataloaders(dataset_name=dataset_name, batch_size=64)

    model = create_dvt_model(num_classes=num_classes).to(device)
    if ckpt_file.exists():
        state_dict = torch.load(ckpt_file, map_location=device, weights_only=True)
        model.load_state_dict(state_dict)
        print(f"Loaded weights from {ckpt_file}")
    else:
        print(f"Warning: No pre-trained weights found at {ckpt_file}. Evaluating random initialization.")

    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="macro", zero_division=0
    )

    print("\nEvaluation Metrics:")
    print(f"Accuracy:  {acc * 100:.2f}%")
    print(f"Precision: {precision * 100:.2f}%")
    print(f"Recall:    {recall * 100:.2f}%")
    print(f"F1 Score:  {f1 * 100:.2f}%")

    target_names = CIFAR10_CLASSES if dataset_name.lower() == "cifar10" else None
    report_dict = classification_report(
        all_labels, all_preds, target_names=target_names, output_dict=True, zero_division=0
    )
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=target_names, zero_division=0))

    cm = confusion_matrix(all_labels, all_preds)

    metrics_payload = {
        "dataset": dataset_name,
        "weights_loaded": ckpt_file.exists(),
        "accuracy": round(float(acc * 100), 2),
        "precision_macro": round(float(precision * 100), 2),
        "recall_macro": round(float(recall * 100), 2),
        "f1_macro": round(float(f1 * 100), 2),
        "classification_report": report_dict,
        "confusion_matrix": cm.tolist(),
    }
    with open(out_dir / "evaluation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    plt.figure(figsize=(10, 8))
    labels_arg = target_names if target_names else "auto"
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels_arg, yticklabels=labels_arg)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title(f"NeuroDVT Confusion Matrix ({dataset_name.upper()})")
    plt.tight_layout()
    cm_path = out_dir / "confusion_matrix.png"
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"Confusion matrix saved to {cm_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate NeuroDVT model")
    parser.add_argument("--weights", type=str, default=str(BASE_DIR / "checkpoints" / "best_model.pth"))
    parser.add_argument("--dataset", type=str, default="cifar10", choices=["cifar10", "cifar100", "svhn"])
    args = parser.parse_args()
    evaluate(model_path=args.weights, dataset_name=args.dataset)
