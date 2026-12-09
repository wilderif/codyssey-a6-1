"""Generate report figures from the same XOR and MNIST runs used for verification."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from scripts.train_mnist import DEFAULT_MNIST_DIR, Images, read_mnist_split, train_and_predict
from scripts.train_xor import EPOCHS, train_xor
from src.autograd import FloatArray


def save_figure(figure: Figure, filename: str) -> None:
    """Save a report PNG atomically in the repository's figures directory."""
    destination = ROOT / "figures" / filename
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as directory:
        temporary_path = Path(directory) / destination.name
        figure.savefig(temporary_path, dpi=160)
        temporary_path.replace(destination)
    print(f"Saved {destination.relative_to(ROOT)}")


def plot_xor(accuracies: FloatArray) -> None:
    """Plot accuracy after each XOR update and mark the first correct truth table."""
    figure = Figure(figsize=(8, 3.7), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    axes.step(np.arange(accuracies.size), accuracies, where="post", color="#17678e", lw=2.4)
    axes.axhline(0.95, color="#626771", linestyle="--", label="95% accuracy target")
    correct_epochs = np.flatnonzero(accuracies == 1.0)
    if correct_epochs.size:
        epoch = int(correct_epochs[0])
        axes.scatter(epoch, 1.0, color="#17678e", zorder=3)
        axes.annotate(
            f"First 4/4 correct (epoch {epoch})",
            xy=(epoch, 1.0),
            xytext=(18, -55),
            textcoords="offset points",
            arrowprops={"arrowstyle": "->", "color": "#17678e"},
        )
    axes.set(
        title="XOR accuracy with He initialization and SGD",
        xlabel="Epoch",
        ylabel="Accuracy on the four XOR inputs",
        xlim=(0, EPOCHS),
        ylim=(0, 1.08),
        yticks=[0.0, 0.25, 0.50, 0.75, 1.0],
    )
    axes.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    axes.grid(alpha=0.25)
    axes.legend(loc="lower right")
    save_figure(figure, "xor-accuracy.png")


def plot_mnist(images: Images, labels: NDArray[np.int64], predictions: NDArray[np.int64]) -> None:
    """Show the first six test images and the first six errors in dataset order."""
    figure = Figure(figsize=(10, 4.5), layout="constrained")
    FigureCanvasAgg(figure)
    correct = predictions == labels
    n_images = 6
    figure.suptitle(f"MNIST after one epoch · {correct.sum():,}/{labels.size:,} correct", fontsize=15)
    groups = (
        ("First test images", np.arange(min(n_images, labels.size))),
        ("First misclassified test images", np.flatnonzero(~correct)[:n_images]),
    )
    for panel, (title, indices) in zip(figure.subfigures(nrows=2, hspace=0.07), groups, strict=True):
        panel.suptitle(title, fontsize=11)
        axes = panel.subplots(ncols=n_images)
        for axis in axes:
            axis.set_axis_off()
        if indices.size == 0:
            panel.text(0.5, 0.5, "No misclassified images", ha="center", va="center")
        for axis, index in zip(axes, indices):
            axis.imshow(images[index].reshape(28, 28), cmap="gray_r", vmin=0, vmax=255)
            color = "#20252c" if correct[index] else "#a63522"
            axis.set_title(f"#{index}  True {labels[index]}  Pred {predictions[index]}", fontsize=9, color=color)
    save_figure(figure, "mnist-predictions.png")


def main() -> int:
    """Load MNIST IDX files, rerun training, and write both verification figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mnist-dir", type=Path, default=DEFAULT_MNIST_DIR,
        help="Directory containing the four MNIST IDX .gz files (default: data/mnist)",
    )
    args = parser.parse_args()

    try:
        train = read_mnist_split(args.mnist_dir, "train")
        images, labels = read_mnist_split(args.mnist_dir, "t10k")
    except (OSError, EOFError, ValueError) as error:
        parser.error(str(error))

    _, accuracies = train_xor("he")
    plot_xor(accuracies)
    loss, predictions = train_and_predict(train, images)
    plot_mnist(images, labels, predictions)
    accuracy = np.mean(predictions == labels)
    print(f"MNIST epoch 1 | mean training loss {loss:.6f} | test accuracy {accuracy:.2%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
