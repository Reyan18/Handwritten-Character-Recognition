"""Central configuration for training and inference."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

# Dataset: "mnist" (digits 0-9) or "emnist" (letters A-Z)
DATASET = "mnist"
EMNIST_SPLIT = "letters"  # balanced | byclass | letters | digits | mnist

# Training
BATCH_SIZE = 128
EPOCHS = 10
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 0  # set >0 on Linux/macOS if desired

# Image
IMAGE_SIZE = 28
IN_CHANNELS = 1

# CRNN (sequence / word recognition)
CRNN_IMAGE_HEIGHT = 32
CRNN_MAX_WIDTH = 128
CRNN_HIDDEN_SIZE = 256
CRNN_NUM_LSTM_LAYERS = 2

# Reproducibility
SEED = 42
