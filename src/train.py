"""Training utilities for CNN and CRNN models."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR
from tqdm import tqdm

from src.config import (
    BATCH_SIZE,
    CRNN_HIDDEN_SIZE,
    CRNN_IMAGE_HEIGHT,
    CRNN_MAX_WIDTH,
    CRNN_NUM_LSTM_LAYERS,
    DATASET,
    EPOCHS,
    LEARNING_RATE,
    MODEL_DIR,
    SEED,
    WEIGHT_DECAY,
)
from src.data_loader import create_crnn_dataloaders, create_dataloaders
from src.models.cnn import CharacterCNN
from src.models.crnn import CRNN


def set_seed(seed: int = SEED) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_epoch_cnn(
    model: nn.Module,
    loader,
    criterion,
    optimizer,
    device: torch.device,
) -> tuple[float, float]:
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(loader, desc="Train", leave=False):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

    return total_loss / total, 100.0 * correct / total


@torch.no_grad()
def evaluate_cnn(
    model: nn.Module,
    loader,
    criterion,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(loader, desc="Eval", leave=False):
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

    return total_loss / total, 100.0 * correct / total


def train_cnn(
    dataset: str = DATASET,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    lr: float = LEARNING_RATE,
) -> Path:
    set_seed()
    device = get_device()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    train_loader, test_loader, num_classes = create_dataloaders(dataset, batch_size)
    model = CharacterCNN(num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    scheduler = StepLR(optimizer, step_size=5, gamma=0.5)

    best_acc = 0.0
    save_path = MODEL_DIR / f"cnn_{dataset}.pt"

    print(f"Training CNN on {dataset.upper()} | device={device} | classes={num_classes}")

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_epoch_cnn(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_acc = evaluate_cnn(model, test_loader, criterion, device)
        scheduler.step()

        print(
            f"Epoch {epoch}/{epochs} | "
            f"train_loss={train_loss:.4f} acc={train_acc:.2f}% | "
            f"val_loss={val_loss:.4f} acc={val_acc:.2f}%"
        )

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "num_classes": num_classes,
                    "dataset": dataset,
                    "val_accuracy": val_acc,
                },
                save_path,
            )

    print(f"Best validation accuracy: {best_acc:.2f}%")
    print(f"Model saved to {save_path}")
    return save_path


def _word_to_ctc_targets(words: list[str], dataset: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert word strings to CTC target tensor and lengths."""
    targets: list[int] = []
    lengths: list[int] = []

    for word in words:
        if dataset == "emnist":
            ids = [ord(c.upper()) - ord("A") + 1 for c in word]
        else:
            ids = [int(c) + 1 for c in word]
        targets.extend(ids)
        lengths.append(len(ids))

    return torch.tensor(targets, dtype=torch.long), torch.tensor(lengths, dtype=torch.long)


def train_epoch_crnn(
    model: nn.Module,
    loader,
    criterion,
    optimizer,
    device: torch.device,
    dataset: str,
) -> float:
    model.train()
    total_loss = 0.0
    count = 0

    for images, words, _ in tqdm(loader, desc="Train CRNN", leave=False):
        images = images.to(device)
        log_probs = model(images)
        input_lengths = torch.full(
            (images.size(0),), log_probs.size(0), dtype=torch.long
        )
        targets, target_lengths = _word_to_ctc_targets(words, dataset)
        targets = targets.to(device)
        target_lengths = target_lengths.to(device)

        optimizer.zero_grad()
        loss = criterion(log_probs, targets, input_lengths, target_lengths)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        count += 1

    return total_loss / max(count, 1)


@torch.no_grad()
def evaluate_crnn(
    model: nn.Module,
    loader,
    device: torch.device,
    dataset: str,
) -> float:
    from src.models.crnn import ctc_decode

    model.eval()
    correct = 0
    total = 0

    for images, words, _ in tqdm(loader, desc="Eval CRNN", leave=False):
        images = images.to(device)
        log_probs = model(images)
        decoded = ctc_decode(log_probs)

        for pred_ids, word in zip(decoded, words):
            if dataset == "emnist":
                pred = "".join(chr(ord("A") + i) for i in pred_ids)
            else:
                pred = "".join(str(i) for i in pred_ids)
            if pred == word:
                correct += 1
            total += 1

    return 100.0 * correct / max(total, 1)


def train_crnn(
    dataset: str = "emnist",
    epochs: int = EPOCHS,
    batch_size: int = 32,
    lr: float = LEARNING_RATE,
) -> Path:
    set_seed()
    device = get_device()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    train_loader, test_loader, num_classes = create_crnn_dataloaders(
        dataset_name=dataset,
        batch_size=batch_size,
        max_width=CRNN_MAX_WIDTH,
        image_height=CRNN_IMAGE_HEIGHT,
    )
    model = CRNN(
        num_classes=num_classes,
        hidden_size=CRNN_HIDDEN_SIZE,
        num_lstm_layers=CRNN_NUM_LSTM_LAYERS,
    ).to(device)
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = Adam(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)

    save_path = MODEL_DIR / f"crnn_{dataset}.pt"
    best_acc = 0.0

    print(f"Training CRNN on synthetic {dataset.upper()} words | device={device}")

    for epoch in range(1, epochs + 1):
        train_loss = train_epoch_crnn(
            model, train_loader, criterion, optimizer, device, dataset
        )
        val_acc = evaluate_crnn(model, test_loader, device, dataset)
        print(
            f"Epoch {epoch}/{epochs} | train_loss={train_loss:.4f} | "
            f"word_acc={val_acc:.2f}%"
        )

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "num_classes": num_classes,
                    "dataset": dataset,
                    "word_accuracy": val_acc,
                },
                save_path,
            )

    print(f"Best word accuracy: {best_acc:.2f}%")
    print(f"Model saved to {save_path}")
    return save_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train handwritten character models")
    parser.add_argument(
        "--model",
        choices=["cnn", "crnn"],
        default="cnn",
        help="Model type: cnn (single char) or crnn (sequence)",
    )
    parser.add_argument(
        "--dataset",
        choices=["mnist", "emnist"],
        default=DATASET,
        help="Dataset for training",
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    args = parser.parse_args()

    if args.model == "cnn":
        train_cnn(args.dataset, args.epochs, args.batch_size, args.lr)
    else:
        train_crnn(args.dataset, args.epochs, args.batch_size, args.lr)


if __name__ == "__main__":
    main()
