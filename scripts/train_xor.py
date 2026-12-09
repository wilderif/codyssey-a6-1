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
TARGET_LOSS = 0.1
TARGET_ACCURACY = 0.95


def train_xor(initialization: Initialization) -> tuple[FloatArray, FloatArray]:
    """Return the loss and accuracy at epoch 0 and after each full-batch SGD step."""
    # Each update uses all four rows of the XOR truth table.
    inputs = Tensor([[0, 0], [0, 1], [1, 0], [1, 1]])
    targets = np.array([0, 1, 1, 0])
    rng = np.random.default_rng(SEED)
    hidden_layer = Linear(2, HIDDEN_UNITS, initialization, rng=rng)
    activation = ReLU()
    output_layer = Linear(HIDDEN_UNITS, 2, initialization, rng=rng)
    parameters = hidden_layer.parameters() + output_layer.parameters()
    optimizer = SGD(parameters, learning_rate=LEARNING_RATE)
    losses = np.empty(EPOCHS + 1)
    accuracies = np.empty(EPOCHS + 1)

    for epoch in range(EPOCHS + 1):
        hidden_features = activation(hidden_layer(inputs))
        logits = output_layer(hidden_features)
        loss = cross_entropy(logits, targets)
        predictions = logits.data.argmax(axis=1)
        losses[epoch] = loss.data.item()
        accuracies[epoch] = np.mean(predictions == targets)

        # Stop after recording the metrics for the final update.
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

    # Epoch zero measures the initial parameters, so check only trained epochs.
    loss_target_met = losses[1:] < TARGET_LOSS
    accuracy_target_met = accuracies[1:] >= TARGET_ACCURACY
    passing_epochs = np.flatnonzero(loss_target_met | accuracy_target_met) + 1
    if passing_epochs.size == 0:
        print(f"[FAIL] He initialization missed both XOR targets within {EPOCHS} epochs")
        return 1
    print(f"[PASS] He initialization met an XOR target at epoch {passing_epochs[0]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
