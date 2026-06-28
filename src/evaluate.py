"""Evaluation script for trained CNN and CRNN models."""

from __future__ import annotations

import argparse

import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix

from src.config import BATCH_SIZE, DATASET, MODEL_DIR
from src.data_loader import create_crnn_dataloaders, create_dataloaders, get_class_name
from src.models.cnn import CharacterCNN
from src.models.crnn import CRNN, ctc_decode
from src.train import evaluate_cnn, evaluate_crnn, get_device


@torch.no_grad()
def evaluate_cnn_detailed(
    model: nn.Module,
    loader,
    dataset: str,
    device: torch.device,
) -> None:
    model.eval()
    all_preds: list[int] = []
    all_labels: list[int] = []

    for images, labels in loader:
        images = images.to(device)
        outputs = model(images)
        _, predicted = outputs.max(1)
        all_preds.extend(predicted.cpu().tolist())
        all_labels.extend(labels.tolist())

    target_names = [get_class_name(dataset, i) for i in range(model.fc2.out_features)]
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=target_names))

    print("Confusion Matrix (first 10 classes shown if larger):")
    cm = confusion_matrix(all_labels, all_preds)
    n = min(10, cm.shape[0])
    print(cm[:n, :n])


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained models")
    parser.add_argument("--model", choices=["cnn", "crnn"], default="cnn")
    parser.add_argument("--dataset", choices=["mnist", "emnist"], default=DATASET)
    parser.add_argument("--checkpoint", type=str, default=None)
    args = parser.parse_args()

    device = get_device()
    ckpt_path = (
        args.checkpoint
        or str(MODEL_DIR / f"{args.model}_{args.dataset}.pt")
    )

    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    num_classes = checkpoint["num_classes"]

    if args.model == "cnn":
        model = CharacterCNN(num_classes=num_classes).to(device)
        model.load_state_dict(checkpoint["model_state_dict"])
        _, test_loader, _ = create_dataloaders(args.dataset, BATCH_SIZE)
        criterion = nn.CrossEntropyLoss()
        loss, acc = evaluate_cnn(model, test_loader, criterion, device)
        print(f"CNN Test Loss: {loss:.4f} | Accuracy: {acc:.2f}%")
        evaluate_cnn_detailed(model, test_loader, args.dataset, device)
    else:
        model = CRNN(num_classes=num_classes).to(device)
        model.load_state_dict(checkpoint["model_state_dict"])
        _, test_loader, _ = create_crnn_dataloaders(dataset_name=args.dataset)
        acc = evaluate_crnn(model, test_loader, device, args.dataset)
        print(f"CRNN Word Accuracy: {acc:.2f}%")


if __name__ == "__main__":
    main()
