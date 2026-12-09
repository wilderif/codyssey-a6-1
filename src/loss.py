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
    labels = np.asarray(targets)
    if labels.shape != (batch_size,) or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("Expected one integer target per logit row")
    if (labels < 0).any() or (labels >= n_classes).any():
        raise ValueError("Target class indices must be in [0, classes)")

    # Center each row before exponentiation and read the correct class in log space.
    shifted = values - values.max(axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    normalizer = exponentials.sum(axis=1, keepdims=True)
    rows = np.arange(batch_size)
    loss = (np.log(normalizer[:, 0]) - shifted[rows, labels]).mean()

    # The logit derivative is (softmax - one_hot(target)) / batch_size.
    logit_gradient = exponentials / normalizer
    logit_gradient[rows, labels] -= 1.0

    def backward(gradient: FloatArray) -> tuple[FloatArray]:
        """Scale the saved logit derivative by the upstream scalar gradient."""
        return (logit_gradient * (gradient / batch_size),)

    return Tensor._from_operation(loss, (logits,), backward)
