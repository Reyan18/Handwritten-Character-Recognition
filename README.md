# Handwritten Character Recognition

Identify handwritten digits and letters using **image processing** and **deep learning**.

## Features

| Component | Description |
|-----------|-------------|
| **Datasets** | MNIST (digits 0–9), EMNIST (letters A–Z) |
| **CNN** | Single-character classification |
| **CRNN** | Word/sequence recognition via BiLSTM + CTC |
| **Preprocessing** | Otsu thresholding, cropping, normalization, augmentation |

## Project Structure

```
├── main.py                 # CLI entry point
├── requirements.txt
├── src/
│   ├── config.py           # Hyperparameters & paths
│   ├── data_loader.py      # MNIST / EMNIST / synthetic word data
│   ├── preprocessing.py    # Image processing utilities
│   ├── train.py            # Training loops
│   ├── evaluate.py         # Metrics & confusion matrix
│   ├── predict.py          # Inference on custom images
│   └── models/
│       ├── cnn.py          # Character CNN
│       └── crnn.py         # Sequence CRNN (extendable)
├── data/                   # Auto-downloaded datasets
└── models/                 # Saved checkpoints
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

### Train CNN on MNIST (digits)

```bash
python main.py train --model cnn --dataset mnist --epochs 10
```

### Train CNN on EMNIST (letters)

```bash
python main.py train --model cnn --dataset emnist --epochs 10
```

### Train CRNN for word recognition

Builds synthetic words from EMNIST characters; extendable to real line images.

```bash
python main.py train --model crnn --dataset emnist --epochs 15
```

### Evaluate

```bash
python main.py evaluate --model cnn --dataset mnist
python src/evaluate.py --model cnn --dataset emnist
```

### Predict on a custom image

Dark strokes on light background (MNIST-style). Light-on-dark images are auto-inverted.

```bash
python main.py predict sample.png --model cnn --dataset mnist
python main.py predict word.png --model crnn --dataset emnist
```

## Architecture

### CNN (single character)

```
Input (28×28×1)
  → Conv32 → Pool → Conv64 → Pool → Conv128 → Pool
  → FC256 → Dropout → FC(num_classes)
```

### CRNN (sequence / word)

```
Input (H×W×1)
  → CNN feature extractor
  → BiLSTM
  → Linear + CTC decoding
```

CTC (Connectionist Temporal Classification) allows training without character-level alignment, making it suitable for full word or sentence recognition when extended with longer sequences and real text-line datasets (e.g., IAM, Bentham).

## Expected Performance

| Model | Dataset | Typical Accuracy |
|-------|---------|------------------|
| CNN   | MNIST   | ~99%             |
| CNN   | EMNIST  | ~85–92%          |
| CRNN  | Synthetic words | ~70–90% (depends on epochs) |

## Extending to Sentence Recognition

1. Replace `SyntheticWordDataset` with a line-level dataset (IAM Handwriting Database).
2. Increase `CRNN_MAX_WIDTH` in `src/config.py`.
3. Add a character lexicon or language model for beam search decoding.
4. Optionally swap greedy CTC decode with `torchaudio` beam search.


for digit recognition run:
python main.py predict test.png --model cnn --dataset mnist 

and for word recognition(not working rn), run:
python main.py predict word.png --model crnn --dataset emnist 