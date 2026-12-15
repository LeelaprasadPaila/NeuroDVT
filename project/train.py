import argparse
import json
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from dataset_loader import get_dataloaders
from models.dvt_model import create_dvt_model
from utils import set_seed

BASE_DIR = Path(__file__).resolve().parent


def train(
    dataset_name: str = "cifar10",
    batch_size: int = 64,
    epochs: int = 100,
    lr: float = 0.003,
    weight_decay: float = 0.05,
    num_branches: int = 16,
    save_dir: str | Path | None = None,
    seed: int = 42,
) -> None:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = Path(save_dir) if save_dir else BASE_DIR / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print(f"Using device: {device} | Dataset: {dataset_name} | Epochs: {epochs}")

    train_loader, test_loader, num_classes = get_dataloaders(
        dataset_name=dataset_name, batch_size=batch_size
    )

    model = create_dvt_model(num_classes=num_classes, num_branches=num_branches).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = {
        "dataset": dataset_name,
        "epochs": epochs,
        "lr": lr,
        "weight_decay": weight_decay,
        "num_branches": num_branches,
        "train_loss": [],
        "val_loss": [],
        "test_acc": [],
    }

    best_acc = 0.0

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}")
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()

            # Gradient clipping for Transformer stability
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        epoch_loss = running_loss / len(train_loader)
        history["train_loss"].append(round(epoch_loss, 4))

        # Validation
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        avg_val_loss = val_loss / len(test_loader)
        accuracy = 100.0 * correct / total
        history["val_loss"].append(round(avg_val_loss, 4))
        history["test_acc"].append(round(accuracy, 2))

        print(
            f"Epoch {epoch + 1}: Train Loss={epoch_loss:.4f}, "
            f"Val Loss={avg_val_loss:.4f}, Val Acc={accuracy:.2f}%"
        )

        scheduler.step()

        if accuracy > best_acc:
            best_acc = accuracy
            torch.save(model.state_dict(), ckpt_dir / "best_model.pth")

        with open(ckpt_dir / "history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

    print(f"Training complete. Best validation accuracy: {best_acc:.2f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train NeuroDVT model")
    parser.add_argument("--dataset", type=str, default="cifar10", choices=["cifar10", "cifar100", "svhn"])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--branches", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train(
        dataset_name=args.dataset,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        num_branches=args.branches,
        seed=args.seed,
    )
