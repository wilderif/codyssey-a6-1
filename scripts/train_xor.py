"""Train a small XOR classifier with SGD and verify the He initialization result."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Literal

import numpy as np

# Direct script execution puts scripts/ on the import path.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.autograd import FloatArray
from src.layer import Linear, ReLU
from src.loss import cross_entropy
from src.optimizer import SGD
from src.tensor import Tensor

Initialization = Literal["zero", "random", "he"]
SEED = 42
EPOCHS = 100
HIDDEN_UNITS = 8
LEARNING_RATE = 0.5


def train_xor(initialization: Initialization) -> tuple[FloatArray, FloatArray]:
    """Return the loss and accuracy at epoch 0 and after each full-batch SGD step."""
    inputs = Tensor([[0, 0], [0, 1], [1, 0], [1, 1]])
    targets = np.array([0, 1, 1, 0])
    rng = np.random.default_rng(SEED)
    hidden = Linear(2, HIDDEN_UNITS, initialization, rng=rng)
    relu = ReLU()
    output = Linear(HIDDEN_UNITS, 2, initialization, rng=rng)
    optimizer = SGD(hidden.parameters() + output.parameters(), learning_rate=LEARNING_RATE)
    losses = np.empty(EPOCHS + 1)
    accuracies = np.empty(EPOCHS + 1)

    for epoch in range(EPOCHS + 1):
        logits = output(relu(hidden(inputs)))
        loss = cross_entropy(logits, targets)
        losses[epoch] = loss.data.item()
        accuracies[epoch] = np.mean(logits.data.argmax(axis=1) == targets)
        if epoch == EPOCHS:
            break

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    return losses, accuracies


def main() -> int:
    """Print the He run and fail if neither assignment threshold is met."""
    losses, accuracies = train_xor("he")
    print(f"XOR | He | seed {SEED} | SGD learning rate {LEARNING_RATE:g}")
    for epoch in (0, 5, 10, 25, 50, EPOCHS):
        print(f"Epoch {epoch:3d} | loss {losses[epoch]:.6f} | accuracy {accuracies[epoch]:.1%}")

    passed = np.flatnonzero((losses[1:] < 0.1) | (accuracies[1:] >= 0.95))
    if passed.size == 0:
        print(f"[FAIL] He initialization missed both XOR targets within {EPOCHS} epochs")
        return 1
    print(f"[PASS] He initialization met an XOR target at epoch {passed[0] + 1}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
