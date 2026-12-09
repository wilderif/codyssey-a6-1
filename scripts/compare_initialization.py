"""Compare Zero, Random, and He on XOR and save their loss curves as a PNG."""

from __future__ import annotations

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

# Direct script execution puts scripts/ on the import path.
ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from scripts.train_xor import EPOCHS, HIDDEN_UNITS, LEARNING_RATE, SEED, Initialization, train_xor
from src.autograd import FloatArray

FIGURES_DIR = ROOT / "figures"
INITIALIZATIONS: tuple[Initialization, ...] = ("zero", "random", "he")
COLORS = ("#626771", "#ab5204", "#17678e")
EARLY_EPOCHS = 20


def _save_figure(figure: Figure, filename: str) -> None:
    """Render a PNG to a temporary file before replacing the report image."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=FIGURES_DIR) as directory:
        temporary_path = Path(directory) / filename
        figure.savefig(temporary_path, dpi=160)
        temporary_path.replace(FIGURES_DIR / filename)
    print(f"Saved {FIGURES_DIR.name}/{filename}")


def save_loss_figure(losses: dict[Initialization, FloatArray]) -> None:
    """Plot the full training run and its first 20 epochs on the same loss scale."""
    figure = Figure(figsize=(10, 4.1), layout="constrained")
    FigureCanvasAgg(figure)
    full_axes, early_axes = figure.subplots(ncols=2, sharey=True)
    epochs = np.arange(EPOCHS + 1)
    styles = ("--", "-.", "-")
    for name, color, style in zip(INITIALIZATIONS, COLORS, styles, strict=True):
        for axes in (full_axes, early_axes):
            axes.plot(epochs, losses[name], label=name.title(), color=color, linestyle=style, lw=2)

    figure.suptitle("XOR training loss by weight initialization")
    full_axes.set(
        title="All epochs",
        xlabel="Epoch",
        ylabel="Mean cross-entropy loss",
        xlim=(0, EPOCHS),
        ylim=(0, None),
    )
    early_axes.set(
        title=f"First {EARLY_EPOCHS} epochs",
        xlabel="Epoch",
        xlim=(0, EARLY_EPOCHS),
        xticks=np.arange(0, EARLY_EPOCHS + 1, 5),
    )
    full_axes.legend()
    for axes in (full_axes, early_axes):
        axes.grid(alpha=0.25)

    _save_figure(figure, "initialization-loss.png")


def save_loss_reduction_figure(losses: dict[Initialization, FloatArray]) -> None:
    """Plot how much each run's loss fell from its own epoch-zero value."""
    figure = Figure(figsize=(8, 4.3), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    epochs = np.array([1, 5, EARLY_EPOCHS])
    positions = np.arange(len(epochs))
    width = 0.23
    for offset, (name, color) in enumerate(zip(INITIALIZATIONS, COLORS, strict=True), start=-1):
        curve = losses[name]
        loss_reduction = curve[0] - curve[epochs]
        bar_positions = positions + offset * width
        bars = axes.bar(bar_positions, loss_reduction, width, label=name.title(), color=color)
        axes.bar_label(bars, fmt="%.3f", padding=3)

    axes.set_title("XOR loss reduction from epoch 0")
    axes.set_xlabel("Epoch")
    axes.set_ylabel("Initial loss − current loss")
    axes.set_xticks(positions, epochs)
    axes.margins(y=0.12)
    axes.set_axisbelow(True)
    axes.grid(axis="y", alpha=0.25)
    axes.legend(loc="upper left")
    _save_figure(figure, "initialization-loss-reduction.png")


def main() -> int:
    """Run the controlled comparison and verify that Zero initialization stays flat."""
    losses: dict[Initialization, FloatArray] = {}
    zero_check_epoch = 50
    reported_epochs = (0, 5, EARLY_EPOCHS, zero_check_epoch, EPOCHS)
    print(f"XOR | 2-{HIDDEN_UNITS}-2 | seed {SEED} | SGD learning rate {LEARNING_RATE:g}")
    print("Initialization | " + " | ".join(f"Epoch {epoch}" for epoch in reported_epochs))
    for name in INITIALIZATIONS:
        curve, _ = train_xor(name)
        losses[name] = curve
        values = " | ".join(f"{curve[epoch]:.6f}" for epoch in reported_epochs)
        print(f"{name.title():14} | {values}")

    save_loss_figure(losses)
    save_loss_reduction_figure(losses)
    zero_curve = losses["zero"]
    if not np.allclose(zero_curve[: zero_check_epoch + 1], zero_curve[0], rtol=0.0, atol=1e-12):
        print(f"[FAIL] Zero initialization did not stay flat for {zero_check_epoch} epochs")
        return 1
    print(f"[PASS] Zero initialization kept the initial loss for {zero_check_epoch} epochs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
