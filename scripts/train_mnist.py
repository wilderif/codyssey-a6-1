"""Train and verify an MNIST classifier using the original IDX files."""

from __future__ import annotations

import argparse
import gzip
import struct
import sys
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

# Direct script execution puts scripts/ on the import path.
ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from src.layer import Linear, ReLU
from src.loss import cross_entropy
from src.optimizer import Adam
from src.tensor import Tensor

Images = NDArray[np.uint8]
MnistSplit = tuple[Images, NDArray[np.int64]]
DEFAULT_MNIST_DIR = ROOT / "data" / "mnist"
SEED = 42
BATCH_SIZE = 64
HIDDEN_UNITS = 64
LEARNING_RATE = 0.003
N_CLASSES = 10
IMAGE_SHAPE = (28, 28)

# IDX headers use big-endian 32-bit integers for the magic number, count, and dimensions.
IMAGE_HEADER = struct.Struct(">4I")
LABEL_HEADER = struct.Struct(">2I")
IMAGE_MAGIC = 2051
LABEL_MAGIC = 2049


def read_mnist_split(directory: Path, prefix: str) -> MnistSplit:
    """Parse one gzip-compressed IDX image and label pair as flat pixels and class indices."""
    with gzip.open(directory / f"{prefix}-images-idx3-ubyte.gz", "rb") as file:
        image_data = file.read()
    with gzip.open(directory / f"{prefix}-labels-idx1-ubyte.gz", "rb") as file:
        label_data = file.read()

    if len(image_data) < IMAGE_HEADER.size or len(label_data) < LABEL_HEADER.size:
        raise ValueError(f"{prefix}: incomplete MNIST IDX header")

    image_magic, image_count, rows, columns = IMAGE_HEADER.unpack_from(image_data)
    label_magic, label_count = LABEL_HEADER.unpack_from(label_data)
    if (image_magic, label_magic) != (IMAGE_MAGIC, LABEL_MAGIC) or (rows, columns) != IMAGE_SHAPE:
        raise ValueError(f"{prefix}: expected MNIST IDX images (28 × 28) and labels")
    if image_count == 0 or image_count != label_count:
        raise ValueError(f"{prefix}: image and label counts must match and be nonzero")

    # Each pixel and label takes one byte in the IDX payload.
    pixels_per_image = rows * columns
    expected_image_bytes = IMAGE_HEADER.size + image_count * pixels_per_image
    expected_label_bytes = LABEL_HEADER.size + label_count
    if len(image_data) != expected_image_bytes or len(label_data) != expected_label_bytes:
        raise ValueError(f"{prefix}: IDX payload size does not match the header")

    pixels = np.frombuffer(image_data, dtype=np.uint8, offset=IMAGE_HEADER.size)
    images = pixels.reshape(image_count, pixels_per_image)
    label_bytes = np.frombuffer(label_data, dtype=np.uint8, offset=LABEL_HEADER.size)
    labels = label_bytes.astype(np.int64)
    if (labels >= N_CLASSES).any():
        raise ValueError(f"{prefix}: expected class indices from 0 to 9")
    return images, labels


def train_and_predict(train: MnistSplit, test_images: Images) -> tuple[float, NDArray[np.int64]]:
    """Train for one shuffled epoch and return mean training loss and test predictions."""
    train_images, train_labels = train
    rng = np.random.default_rng(SEED)
    hidden_layer = Linear(train_images.shape[1], HIDDEN_UNITS, "he", rng=rng)
    activation = ReLU()
    output_layer = Linear(HIDDEN_UNITS, N_CLASSES, "he", rng=rng)
    parameters = hidden_layer.parameters() + output_layer.parameters()
    optimizer = Adam(parameters, learning_rate=LEARNING_RATE)

    def forward(images: Images) -> Tensor:
        """Scale a batch of flat pixel values to [0, 1] and return class logits."""
        normalized_images = Tensor(images / 255.0)
        hidden_features = activation(hidden_layer(normalized_images))
        return output_layer(hidden_features)

    shuffled_indices = rng.permutation(len(train_labels))
    total_training_loss = 0.0
    for start in range(0, len(shuffled_indices), BATCH_SIZE):
        batch_indices = shuffled_indices[start : start + BATCH_SIZE]
        optimizer.zero_grad()
        logits = forward(train_images[batch_indices])
        batch_loss = cross_entropy(logits, train_labels[batch_indices])
        batch_loss.backward()
        optimizer.step()
        # Recover the sum of sample losses so the epoch mean weights each image equally.
        total_training_loss += batch_loss.data.item() * len(batch_indices)

    predictions = np.empty(len(test_images), dtype=np.int64)
    for start in range(0, len(test_images), BATCH_SIZE):
        batch_slice = slice(start, start + BATCH_SIZE)
        test_logits = forward(test_images[batch_slice])
        # Each row holds the class scores for one image.
        predictions[batch_slice] = test_logits.data.argmax(axis=1)

    mean_training_loss = total_training_loss / len(train_labels)
    return mean_training_loss, predictions


def main() -> int:
    """Load the official MNIST splits and check the one-epoch accuracy target."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mnist-dir", type=Path, default=DEFAULT_MNIST_DIR,
        help="Directory containing the four MNIST IDX .gz files (default: data/mnist)",
    )
    args = parser.parse_args()

    try:
        train = read_mnist_split(args.mnist_dir, "train")
        test_images, test_labels = read_mnist_split(args.mnist_dir, "t10k")
    except (OSError, EOFError, ValueError) as error:
        parser.error(str(error))

    print(f"MNIST (28x28) | train {len(train[1])} | test {len(test_labels)}")
    print(f"He | seed {SEED} | Adam learning rate {LEARNING_RATE:g} | batch size {BATCH_SIZE}")
    loss, predictions = train_and_predict(train, test_images)
    accuracy = float(np.mean(predictions == test_labels))
    print(f"Epoch 1 | mean training loss {loss:.6f} | test accuracy {accuracy:.2%}")
    if accuracy < 0.8:
        print("[FAIL] MNIST test accuracy is below 80% after one epoch")
        return 1
    print("[PASS] MNIST test accuracy reached 80% after one epoch")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
