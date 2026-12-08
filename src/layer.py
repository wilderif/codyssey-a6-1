"""Provide a trainable affine layer and differentiable activation layers."""

from __future__ import annotations

from typing import Literal

import numpy as np

from .autograd import FloatArray
from .tensor import Tensor


class Linear:
    """Apply an affine transform across the last dimension of a tensor."""

    def __init__(
        self,
        n_in: int,
        n_out: int,
        initialization: Literal["zero", "random", "he", "xavier"] = "xavier",
        *,
        rng: np.random.Generator | None = None,
    ) -> None:
        """Create weights of shape (n_in, n_out) and a zero bias of shape (n_out,).

        Pass a NumPy generator to reproduce the weight samples. The feature
        counts must be positive.
        """
        if n_in <= 0 or n_out <= 0:
            raise ValueError("n_in and n_out must be positive")

        shape = (n_in, n_out)
        if initialization == "zero":
            weights = np.zeros(shape)
        else:
            # NumPy expects standard deviation as scale.
            if initialization == "random":
                scale = 1.0
            elif initialization == "he":
                scale = np.sqrt(2.0 / n_in)
            elif initialization == "xavier":
                scale = np.sqrt(2.0 / (n_in + n_out))
            else:
                raise ValueError(f"Unknown weight initialization: {initialization!r}")
            weights = np.random.default_rng(rng).normal(loc=0.0, scale=scale, size=shape)

        self.weight = Tensor(weights)
        self.bias = Tensor(np.zeros(n_out))

    def __call__(self, inputs: Tensor) -> Tensor:
        """Transform inputs with shape (..., n_in) into shape (..., n_out)."""
        n_in = self.weight.data.shape[0]
        if inputs.data.ndim == 0 or inputs.data.shape[-1] != n_in:
            raise ValueError(f"Expected input with last dimension {n_in}, got {inputs.data.shape}")
        return inputs @ self.weight + self.bias

    def parameters(self) -> tuple[Tensor, Tensor]:
        """Return the trainable weight and bias tensors in that order."""
        return self.weight, self.bias


class ReLU:
    """Apply the rectified linear activation elementwise."""

    def __call__(self, inputs: Tensor) -> Tensor:
        """Keep positive inputs and use a gradient of zero at input zero."""
        values = np.maximum(inputs.data, 0.0)

        def backward(gradient: FloatArray) -> tuple[FloatArray]:
            """Pass the upstream gradient only where the input was positive."""
            return (gradient * (values > 0),)

        return Tensor._from_operation(values, (inputs,), backward)


class Sigmoid:
    """Apply the logistic sigmoid elementwise."""

    def __call__(self, inputs: Tensor) -> Tensor:
        """Map each input to a sigmoid value using a bounded exponential."""
        exponential = np.exp(-np.abs(inputs.data))
        denominator = 1.0 + exponential
        values = np.where(inputs.data >= 0.0, 1.0 / denominator, exponential / denominator)

        def backward(gradient: FloatArray) -> tuple[FloatArray]:
            """Use the sigmoid derivative in terms of the cached exponential."""
            # Equivalent to sigmoid(x) * (1 - sigmoid(x)), including in the tails.
            return (gradient * (exponential / denominator**2),)

        return Tensor._from_operation(values, (inputs,), backward)


class Softmax:
    """Normalize logits into probabilities across the last axis."""

    def __call__(self, inputs: Tensor) -> Tensor:
        """Return probabilities with the same shape and a nonempty last axis."""
        logits = inputs.data
        if logits.ndim == 0 or logits.shape[-1] == 0:
            raise ValueError("Softmax requires a nonempty last axis")

        # Center each group of logits so its largest exponential is one.
        shifted = logits - logits.max(axis=-1, keepdims=True)
        exponentials = np.exp(shifted)
        probabilities = exponentials / exponentials.sum(axis=-1, keepdims=True)

        def backward(gradient: FloatArray) -> tuple[FloatArray]:
            """Apply the softmax Jacobian through a weighted sum."""
            weighted_sum = (gradient * probabilities).sum(axis=-1, keepdims=True)
            return (probabilities * (gradient - weighted_sum),)

        return Tensor._from_operation(probabilities, (inputs,), backward)
