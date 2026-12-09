"""Compute a differentiable multiclass cross-entropy loss from classifier logits."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from .autograd import FloatArray
from .tensor import Tensor


def cross_entropy(logits: Tensor, targets: ArrayLike) -> Tensor:
    """Return the mean cross-entropy for logits of shape (batch, classes).

    Targets contain one integer class index per sample. The scalar result
    backpropagates through logits without differentiating the target indices.
    """
    values = logits.data
    if values.ndim != 2 or values.size == 0:
        raise ValueError("Expected a nonempty (batch, classes) array of logits")

    batch_size, n_classes = values.shape
    labels = np.asarray(targets)  # Each sample's target class index.
    if labels.shape != (batch_size,) or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("Expected one integer target per logit row")
    if (labels < 0).any() or (labels >= n_classes).any():
        raise ValueError("Target class indices must be in [0, classes)")

    # Subtract each row's maximum to keep exponentiation stable.
    shifted_logits = values - values.max(axis=1, keepdims=True)
    exp_logits = np.exp(shifted_logits)
    sum_exp_logits = exp_logits.sum(axis=1, keepdims=True)
    # Log-softmax gives one log probability per class in each row.
    log_probabilities = shifted_logits - np.log(sum_exp_logits)

    rows = np.arange(batch_size)  # Each sample's row index.
    target_log_probabilities = log_probabilities[rows, labels]
    sample_losses = -target_log_probabilities
    mean_loss = sample_losses.mean()

    probabilities = exp_logits / sum_exp_logits
    # Each one-hot row has a one at the target class index.
    one_hot_targets = np.zeros_like(probabilities)
    one_hot_targets[rows, labels] = 1.0
    sample_logit_gradients = probabilities - one_hot_targets

    def backward(upstream_gradient: FloatArray) -> tuple[FloatArray]:
        """Scale the per-sample logit gradients for the mean loss and the upstream gradient."""
        return (sample_logit_gradients * (upstream_gradient / batch_size),)

    return Tensor._from_operation(mean_loss, (logits,), backward)
