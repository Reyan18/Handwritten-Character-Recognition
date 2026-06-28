from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Handwritten Character Recognition (CNN & CRNN)"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train a model")
    train_parser.add_argument("--model", choices=["cnn", "crnn"], default="cnn")
    train_parser.add_argument("--dataset", choices=["mnist", "emnist"], default="mnist")
    train_parser.add_argument("--epochs", type=int, default=10)
    train_parser.add_argument("--batch-size", type=int, default=128)
    train_parser.add_argument("--lr", type=float, default=1e-3)

    eval_parser = subparsers.add_parser("evaluate", help="Evaluate a trained model")
    eval_parser.add_argument("--model", choices=["cnn", "crnn"], default="cnn")
    eval_parser.add_argument("--dataset", choices=["mnist", "emnist"], default="mnist")
    eval_parser.add_argument("--checkpoint", type=str, default=None)

    pred_parser = subparsers.add_parser("predict", help="Run inference on an image")
    pred_parser.add_argument("image", type=str)
    pred_parser.add_argument("--model", choices=["cnn", "crnn"], default="cnn")
    pred_parser.add_argument("--dataset", choices=["mnist", "emnist"], default="mnist")
    pred_parser.add_argument("--checkpoint", type=str, default=None)

    args = parser.parse_args()

    if args.command == "train":
        from src.train import train_cnn, train_crnn

        if args.model == "cnn":
            train_cnn(args.dataset, args.epochs, args.batch_size, args.lr)
        else:
            train_crnn(args.dataset, args.epochs, args.batch_size, args.lr)

    elif args.command == "evaluate":
        import torch
        import torch.nn as nn

        from src.config import BATCH_SIZE, MODEL_DIR
        from src.data_loader import create_crnn_dataloaders, create_dataloaders
        from src.models.cnn import CharacterCNN
        from src.models.crnn import CRNN
        from src.train import evaluate_cnn, evaluate_crnn, get_device

        device = get_device()
        ckpt = args.checkpoint or str(MODEL_DIR / f"{args.model}_{args.dataset}.pt")
        checkpoint = torch.load(ckpt, map_location=device, weights_only=False)
        num_classes = checkpoint["num_classes"]

        if args.model == "cnn":
            model = CharacterCNN(num_classes=num_classes).to(device)
            model.load_state_dict(checkpoint["model_state_dict"])
            _, test_loader, _ = create_dataloaders(args.dataset, BATCH_SIZE)
            loss, acc = evaluate_cnn(model, test_loader, nn.CrossEntropyLoss(), device)
            print(f"Accuracy: {acc:.2f}% | Loss: {loss:.4f}")
        else:
            model = CRNN(num_classes=num_classes).to(device)
            model.load_state_dict(checkpoint["model_state_dict"])
            _, test_loader, _ = create_crnn_dataloaders(dataset_name=args.dataset)
            acc = evaluate_crnn(model, test_loader, device, args.dataset)
            print(f"Word accuracy: {acc:.2f}%")

    elif args.command == "predict":
        from src.predict import predict_character, predict_word

        if args.model == "cnn":
            for label, prob in predict_character(
                args.image, args.checkpoint, args.dataset
            ):
                print(f"{label}: {prob:.2%}")
        else:
            print(predict_word(args.image, args.checkpoint, args.dataset))


if __name__ == "__main__":
    main()


