"""Inference for single characters and word sequences."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from src.config import MODEL_DIR
from src.data_loader import get_class_name
from src.models.cnn import CharacterCNN
from src.models.crnn import CRNN, ctc_decode
from src.preprocessing import preprocess_custom_image, sequence_image_to_tensor
from src.train import get_device


def predict_character(
    image_path: str,
    checkpoint: str | None = None,
    dataset: str = "mnist",
    top_k: int = 3,
) -> list[tuple[str, float]]:
    device = get_device()
    ckpt_path = checkpoint or str(MODEL_DIR / f"cnn_{dataset}.pt")

    checkpoint_data = torch.load(ckpt_path, map_location=device, weights_only=False)
    num_classes = checkpoint_data["num_classes"]
    dataset = checkpoint_data.get("dataset", dataset)

    model = CharacterCNN(num_classes=num_classes).to(device)
    model.load_state_dict(checkpoint_data["model_state_dict"])
    model.eval()

    tensor = preprocess_custom_image(image_path).to(device)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0]

    top_probs, top_indices = probs.topk(min(top_k, num_classes))
    results = [
        (get_class_name(dataset, idx.item()), prob.item())
        for prob, idx in zip(top_probs, top_indices)
    ]
    return results


def predict_word(
    image_path: str,
    checkpoint: str | None = None,
    dataset: str = "emnist",
) -> str:
    import cv2

    device = get_device()
    ckpt_path = checkpoint or str(MODEL_DIR / f"crnn_{dataset}.pt")

    checkpoint_data = torch.load(ckpt_path, map_location=device, weights_only=False)
    num_classes = checkpoint_data["num_classes"]
    dataset = checkpoint_data.get("dataset", dataset)

    model = CRNN(num_classes=num_classes).to(device)
    model.load_state_dict(checkpoint_data["model_state_dict"])
    model.eval()

    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    img = 255 - img
    from src.preprocessing import pad_sequence_image
    from src.config import CRNN_IMAGE_HEIGHT, CRNN_MAX_WIDTH

    padded = pad_sequence_image(img, CRNN_MAX_WIDTH, CRNN_IMAGE_HEIGHT)
    tensor = sequence_image_to_tensor(padded).unsqueeze(0).to(device)

    with torch.no_grad():
        log_probs = model(tensor)

    decoded = ctc_decode(log_probs)[0]
    if dataset == "emnist":
        return "".join(chr(ord("A") + i) for i in decoded)
    return "".join(str(i) for i in decoded)


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict handwritten characters or words")
    parser.add_argument("image", type=str, help="Path to input image")
    parser.add_argument("--model", choices=["cnn", "crnn"], default="cnn")
    parser.add_argument("--dataset", choices=["mnist", "emnist"], default="mnist")
    parser.add_argument("--checkpoint", type=str, default=None)
    args = parser.parse_args()

    if not Path(args.image).exists():
        raise FileNotFoundError(f"Image not found: {args.image}")

    if args.model == "cnn":
        results = predict_character(args.image, args.checkpoint, args.dataset)
        print("Top predictions:")
        for label, prob in results:
            print(f"  {label}: {prob:.2%}")
    else:
        word = predict_word(args.image, args.checkpoint, args.dataset)
        print(f"Predicted word: {word}")


if __name__ == "__main__":
    main()
