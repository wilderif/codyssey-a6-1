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


def read_mnist_split(directory: Path, prefix: str) -> MnistSplit:
    """Parse one gzip-compressed IDX image and label pair as flat pixels and class indices."""
    with gzip.open(directory / f"{prefix}-images-idx3-ubyte.gz", "rb") as file:
        image_data = file.read()
    with gzip.open(directory / f"{prefix}-labels-idx1-ubyte.gz", "rb") as file:
        label_data = file.read()

    if len(image_data) < 16 or len(label_data) < 8:
        raise ValueError(f"{prefix}: incomplete MNIST IDX header")

    # IDX stores its header as big-endian 32-bit integers and its payload as bytes.
    image_magic, count, rows, columns = struct.unpack_from(">4I", image_data)
    label_magic, label_count = struct.unpack_from(">2I", label_data)
    if (image_magic, label_magic) != (2051, 2049) or (rows, columns) != (28, 28):
        raise ValueError(f"{prefix}: expected MNIST IDX images (28 × 28) and labels")
    if count == 0 or count != label_count:
        raise ValueError(f"{prefix}: image and label counts must match and be nonzero")
    if len(image_data) != 16 + count * rows * columns or len(label_data) != 8 + count:
        raise ValueError(f"{prefix}: IDX payload size does not match the header")

    images = np.frombuffer(image_data, dtype=np.uint8, offset=16).reshape(count, rows * columns)
    labels = np.frombuffer(label_data, dtype=np.uint8, offset=8).astype(np.int64)
    if (labels >= N_CLASSES).any():
        raise ValueError(f"{prefix}: expected class indices from 0 to 9")
    return images, labels


def train_and_predict(train: MnistSplit, test_images: Images) -> tuple[float, NDArray[np.int64]]:
    """Train for one shuffled epoch and return mean training loss and test predictions."""
    train_images, train_labels = train
    rng = np.random.default_rng(SEED)
    hidden = Linear(train_images.shape[1], HIDDEN_UNITS, "he", rng=rng)
    relu = ReLU()
    output = Linear(HIDDEN_UNITS, N_CLASSES, "he", rng=rng)
    optimizer = Adam(hidden.parameters() + output.parameters(), learning_rate=LEARNING_RATE)

    def forward(images: Images) -> Tensor:
        """Scale a batch of flat pixel values to [0, 1] and return class logits."""
        return output(relu(hidden(Tensor(images / 255.0))))

    order = rng.permutation(len(train_labels))
    loss_sum = 0.0
    for start in range(0, len(order), BATCH_SIZE):
        batch = order[start : start + BATCH_SIZE]
        optimizer.zero_grad()
        loss = cross_entropy(forward(train_images[batch]), train_labels[batch])
        loss.backward()
        optimizer.step()
        # Weight the last batch by its sample count even when it is smaller.
        loss_sum += loss.data.item() * len(batch)

    predictions = np.empty(len(test_images), dtype=np.int64)
    for start in range(0, len(test_images), BATCH_SIZE):
        batch_slice = slice(start, start + BATCH_SIZE)
        predictions[batch_slice] = forward(test_images[batch_slice]).data.argmax(axis=1)

    return loss_sum / len(train_labels), predictions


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
