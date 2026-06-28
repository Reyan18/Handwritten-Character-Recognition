# """Dataset loaders for MNIST and EMNIST."""

# from __future__ import annotations

# from typing import Callable

# import torch
# from torch.utils.data import DataLoader, Dataset
# from torchvision import datasets
# from torchvision import transforms

# from src.config import (
#     BATCH_SIZE,
#     DATA_DIR,
#     DATASET,
#     EMNIST_SPLIT,
#     IMAGE_SIZE,
#     NUM_WORKERS,
#     SEED,
# )
# from src.preprocessing import get_eval_transforms, get_train_transforms


# def _emnist_label_to_char(label: int) -> str:
#     """Map EMNIST letter label (0-25) to A-Z."""
#     return chr(ord("A") + label)


# def _emnist_char_to_label(char: str) -> int:
#     return ord(char.upper()) - ord("A")


# class EMNISTLetters(Dataset):
#     """Wrapper around torchvision EMNIST with zero-indexed A-Z labels."""

#     def __init__(self, root, split: str, train: bool, transform=None, download: bool = True):
#         self.split = split
#         self.dataset = datasets.EMNIST(
#             root,
#             split=split,
#             train=train,
#             download=download,
#             transform=transform,
#         )

#     def __len__(self) -> int:
#         return len(self.dataset)

#     def __getitem__(self, index: int):
#         image, label = self.dataset[index]
#         # EMNIST "letters" uses labels 1-26 (a-z); shift to 0-25 for CrossEntropyLoss
#         if self.split == "letters":
#             label = label - 1
#         return image, label


# def get_num_classes(dataset_name: str) -> int:
#     if dataset_name == "mnist":
#         return 10
#     if dataset_name == "emnist":
#         return 26
#     raise ValueError(f"Unknown dataset: {dataset_name}")


# def get_class_name(dataset_name: str, label: int) -> str:
#     if dataset_name == "mnist":
#         return str(label)
#     return _emnist_label_to_char(label)


# def create_dataloaders(
#     dataset_name: str = DATASET,
#     batch_size: int = BATCH_SIZE,
#     image_size: int = IMAGE_SIZE,
#     emnist_split: str = EMNIST_SPLIT,
# ) -> tuple[DataLoader, DataLoader, int]:
#     """Return train loader, test loader, and number of classes."""
#     train_tf = get_train_transforms(image_size)
#     eval_tf = get_eval_transforms(image_size)

#     if dataset_name == "mnist":
#         train_set = datasets.MNIST(
#             DATA_DIR, train=True, download=True, transform=train_tf
#         )
#         test_set = datasets.MNIST(
#             DATA_DIR, train=False, download=True, transform=eval_tf
#         )
#         num_classes = 10
#     elif dataset_name == "emnist":
#         train_set = EMNISTLetters(
#             DATA_DIR, split=emnist_split, train=True, transform=train_tf
#         )
#         test_set = EMNISTLetters(
#             DATA_DIR, split=emnist_split, train=False, transform=eval_tf
#         )
#         num_classes = 26
#     else:
#         raise ValueError(f"Unknown dataset: {dataset_name}")

#     generator = torch.Generator().manual_seed(SEED)
#     train_loader = DataLoader(
#         train_set,
#         batch_size=batch_size,
#         shuffle=True,
#         num_workers=NUM_WORKERS,
#         generator=generator,
#         pin_memory=torch.cuda.is_available(),
#     )
#     test_loader = DataLoader(
#         test_set,
#         batch_size=batch_size,
#         shuffle=False,
#         num_workers=NUM_WORKERS,
#         pin_memory=torch.cuda.is_available(),
#     )
#     return train_loader, test_loader, num_classes


# class SyntheticWordDataset(Dataset):
#     """
#     Synthetic word dataset for CRNN training.

#     Concatenates individual EMNIST/MNIST characters into horizontal word images.
#     """

#     def __init__(
#         self,
#         char_dataset: Dataset,
#         num_samples: int = 5000,
#         min_word_len: int = 3,
#         max_word_len: int = 8,
#         max_width: int = 128,
#         image_height: int = 32,
#         label_fn: Callable[[int], str] | None = None,
#         seed: int = SEED,
#     ):
#         self.char_dataset = char_dataset
#         self.num_samples = num_samples
#         self.min_word_len = min_word_len
#         self.max_word_len = max_word_len
#         self.max_width = max_width
#         self.image_height = image_height
#         self.label_fn = label_fn or (lambda x: str(x))
#         self.rng = torch.Generator().manual_seed(seed)

#     def __len__(self) -> int:
#         return self.num_samples

#     def __getitem__(self, index: int):
#         word_len = int(
#             torch.randint(
#                 self.min_word_len,
#                 self.max_word_len + 1,
#                 (1,),
#                 generator=self.rng,
#             ).item()
#         )
#         char_tensors: list[torch.Tensor] = []
#         chars: list[str] = []

#         for _ in range(word_len):
#             char_idx = int(
#                 torch.randint(0, len(self.char_dataset), (1,), generator=self.rng).item()
#             )
#             image, label = self.char_dataset[char_idx]
#             char_tensors.append(image)
#             chars.append(self.label_fn(label))

#         word_image = self._build_word_image(char_tensors)
#         return word_image, "".join(chars), chars

#     def _build_word_image(self, char_tensors: list[torch.Tensor]) -> torch.Tensor:
#         import numpy as np
#         from PIL import Image as PILImage
#         from src.preprocessing import pad_sequence_image

#         h = self.image_height
#         gap = 2

#     # Step 1: resize all chars FIRST
#         char_images = []
#         for tensor in char_tensors:
#             arr = (tensor.squeeze().numpy() * 0.3081 + 0.1307) * 255
#             arr = np.clip(arr, 0, 255).astype(np.uint8)
#             scale = h / arr.shape[0]
#             new_w = max(1, int(arr.shape[1] * scale))
#             resized = np.array(PILImage.fromarray(arr).resize((new_w, h)))
#             char_images.append(resized)

#         # Step 2: NOW calculate canvas width from actual resized widths
#         total_w = sum(img.shape[1] for img in char_images) + gap * (len(char_images) - 1)
#         canvas = np.zeros((h, total_w), dtype=np.uint8)

#         # Step 3: paste
#         x = 0
#         for img in char_images:
#             w = img.shape[1]
#             canvas[:, x : x + w] = img
#             x += w + gap

#         padded = pad_sequence_image(canvas, self.max_width, self.image_height)
#         tensor = torch.from_numpy(padded.astype(np.float32) / 255.0)
#         tensor = (tensor - 0.1307) / 0.3081
#         return tensor.unsqueeze(0)

# def create_crnn_dataloaders(
#     dataset_name: str = "emnist",
#     batch_size: int = 32,
#     num_train_samples: int = 8000,
#     num_test_samples: int = 2000,
#     max_width: int = 128,
#     image_height: int = 32,
# ) -> tuple[DataLoader, DataLoader, int]:
#     """Build synthetic word dataloaders for CRNN."""
#     if dataset_name == "emnist":
#         _to_tensor = transforms.ToTensor()
#         base_train = EMNISTLetters(DATA_DIR, split="letters", train=True, transform=_to_tensor)
#         base_test = EMNISTLetters(DATA_DIR, split="letters", train=False, transform=_to_tensor)
#         label_fn = _emnist_label_to_char
#         num_classes = 26
#     else:
#         base_train = EMNISTLetters(DATA_DIR, split="letters", train=True, transform=_to_tensor)
#         base_test = EMNISTLetters(DATA_DIR, split="letters", train=False, transform=_to_tensor)
#         label_fn = lambda x: str(x)
#         num_classes = 10

#     train_set = SyntheticWordDataset(
#         base_train,
#         num_samples=num_train_samples,
#         max_width=max_width,
#         image_height=image_height,
#         label_fn=label_fn,
#     )
#     test_set = SyntheticWordDataset(
#         base_test,
#         num_samples=num_test_samples,
#         max_width=max_width,
#         image_height=image_height,
#         label_fn=label_fn,
#         seed=SEED + 1,
#     )

#     train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
#     test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)
#     return train_loader, test_loader, num_classes

"""Dataset loaders for MNIST and EMNIST."""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch
from PIL import Image as PILImage
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

from src.config import (
    BATCH_SIZE,
    DATA_DIR,
    DATASET,
    EMNIST_SPLIT,
    IMAGE_SIZE,
    NUM_WORKERS,
    SEED,
)
from src.preprocessing import get_eval_transforms, get_train_transforms


def _emnist_label_to_char(label: int) -> str:
    """Map EMNIST letter label (0-25) to A-Z."""
    return chr(ord("A") + label)


def _emnist_char_to_label(char: str) -> int:
    return ord(char.upper()) - ord("A")


class EMNISTLetters(Dataset):
    """Wrapper around torchvision EMNIST with zero-indexed A-Z labels."""

    def __init__(self, root, split: str, train: bool, transform=None, download: bool = True):
        self.split = split
        self.dataset = datasets.EMNIST(
            root,
            split=split,
            train=train,
            download=download,
            transform=transform,
        )

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int):
        image, label = self.dataset[index]
        # EMNIST "letters" uses labels 1-26 (a-z); shift to 0-25 for CrossEntropyLoss
        if self.split == "letters":
            label = label - 1
        return image, label


def get_num_classes(dataset_name: str) -> int:
    if dataset_name == "mnist":
        return 10
    if dataset_name == "emnist":
        return 26
    raise ValueError(f"Unknown dataset: {dataset_name}")


def get_class_name(dataset_name: str, label: int) -> str:
    if dataset_name == "mnist":
        return str(label)
    return _emnist_label_to_char(label)


def create_dataloaders(
    dataset_name: str = DATASET,
    batch_size: int = BATCH_SIZE,
    image_size: int = IMAGE_SIZE,
    emnist_split: str = EMNIST_SPLIT,
) -> tuple[DataLoader, DataLoader, int]:
    """Return train loader, test loader, and number of classes."""
    train_tf = get_train_transforms(image_size)
    eval_tf = get_eval_transforms(image_size)

    if dataset_name == "mnist":
        train_set = datasets.MNIST(
            DATA_DIR, train=True, download=True, transform=train_tf
        )
        test_set = datasets.MNIST(
            DATA_DIR, train=False, download=True, transform=eval_tf
        )
        num_classes = 10
    elif dataset_name == "emnist":
        train_set = EMNISTLetters(
            DATA_DIR, split=emnist_split, train=True, transform=train_tf
        )
        test_set = EMNISTLetters(
            DATA_DIR, split=emnist_split, train=False, transform=eval_tf
        )
        num_classes = 26
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=NUM_WORKERS,
        generator=generator,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, test_loader, num_classes


def crnn_collate_fn(batch):
    """
    Custom collate for SyntheticWordDataset.
    Images are stacked normally; words and chars are kept as lists
    since they have variable lengths and can't be auto-collated.
    """
    images = torch.stack([item[0] for item in batch])
    words = [item[1] for item in batch]
    chars = [item[2] for item in batch]
    return images, words, chars


class SyntheticWordDataset(Dataset):
    """
    Synthetic word dataset for CRNN training.

    Concatenates individual EMNIST/MNIST characters into horizontal word images.
    """

    def __init__(
        self,
        char_dataset: Dataset,
        num_samples: int = 5000,
        min_word_len: int = 3,
        max_word_len: int = 8,
        max_width: int = 128,
        image_height: int = 32,
        label_fn: Callable[[int], str] | None = None,
        seed: int = SEED,
    ):
        self.char_dataset = char_dataset
        self.num_samples = num_samples
        self.min_word_len = min_word_len
        self.max_word_len = max_word_len
        self.max_width = max_width
        self.image_height = image_height
        self.label_fn = label_fn or (lambda x: str(x))
        self.rng = torch.Generator().manual_seed(seed)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int):
        word_len = int(
            torch.randint(
                self.min_word_len,
                self.max_word_len + 1,
                (1,),
                generator=self.rng,
            ).item()
        )
        char_tensors: list[torch.Tensor] = []
        chars: list[str] = []

        for _ in range(word_len):
            char_idx = int(
                torch.randint(0, len(self.char_dataset), (1,), generator=self.rng).item()
            )
            image, label = self.char_dataset[char_idx]
            char_tensors.append(image)
            chars.append(self.label_fn(label))

        word_image = self._build_word_image(char_tensors)
        return word_image, "".join(chars), chars

    def _build_word_image(self, char_tensors: list[torch.Tensor]) -> torch.Tensor:
        from src.preprocessing import pad_sequence_image

        h = self.image_height
        gap = 2

        # FIX 1: Resize each char first, THEN compute canvas width
        char_images = []
        for tensor in char_tensors:
            # FIX 2: tensor is guaranteed to be a torch.Tensor (ToTensor applied at loader)
            arr = (tensor.squeeze().numpy() * 0.3081 + 0.1307) * 255
            arr = np.clip(arr, 0, 255).astype(np.uint8)
            scale = h / arr.shape[0]
            new_w = max(1, int(arr.shape[1] * scale))
            # FIX 3: proper PIL import — PILImage imported at top of file
            resized = np.array(PILImage.fromarray(arr).resize((new_w, h)))
            char_images.append(resized)

        # Canvas width is now computed from actual resized widths — no overflow
        total_w = sum(img.shape[1] for img in char_images) + gap * (len(char_images) - 1)
        canvas = np.zeros((h, total_w), dtype=np.uint8)

        x = 0
        for img in char_images:
            w = img.shape[1]
            canvas[:, x : x + w] = img
            x += w + gap

        padded = pad_sequence_image(canvas, self.max_width, self.image_height)
        out = torch.from_numpy(padded.astype(np.float32) / 255.0)
        out = (out - 0.1307) / 0.3081
        return out.unsqueeze(0)


def create_crnn_dataloaders(
    dataset_name: str = "emnist",
    batch_size: int = 32,
    num_train_samples: int = 8000,
    num_test_samples: int = 2000,
    max_width: int = 128,
    image_height: int = 32,
) -> tuple[DataLoader, DataLoader, int]:
    """Build synthetic word dataloaders for CRNN."""
    # FIX 4: use ToTensor() so char_dataset returns tensors, not PIL Images
    _to_tensor = transforms.ToTensor()

    if dataset_name == "emnist":
        base_train = EMNISTLetters(DATA_DIR, split="letters", train=True, transform=_to_tensor)
        base_test = EMNISTLetters(DATA_DIR, split="letters", train=False, transform=_to_tensor)
        label_fn = _emnist_label_to_char
        num_classes = 26
    else:
        base_train = datasets.MNIST(DATA_DIR, train=True, download=True, transform=_to_tensor)
        base_test = datasets.MNIST(DATA_DIR, train=False, download=True, transform=_to_tensor)
        label_fn = lambda x: str(x)
        num_classes = 10

    train_set = SyntheticWordDataset(
        base_train,
        num_samples=num_train_samples,
        max_width=max_width,
        image_height=image_height,
        label_fn=label_fn,
    )
    test_set = SyntheticWordDataset(
        base_test,
        num_samples=num_test_samples,
        max_width=max_width,
        image_height=image_height,
        label_fn=label_fn,
        seed=SEED + 1,
    )

    # FIX 5: custom collate_fn to handle variable-length words and chars lists
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, collate_fn=crnn_collate_fn)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, collate_fn=crnn_collate_fn)
    return train_loader, test_loader, num_classes
