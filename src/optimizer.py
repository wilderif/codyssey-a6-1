"""Update trainable tensors using SGD or Adam and clear accumulated gradients."""

from __future__ import annotations

from collections.abc import Iterable
from math import isfinite

import numpy as np

from .tensor import Tensor


def _collect_parameters(parameters: Iterable[Tensor]) -> tuple[Tensor, ...]:
    """Store an iterable once and reject missing or duplicate parameter tensors."""
    tensors = tuple(parameters)
    if not tensors:
        raise ValueError("An optimizer requires at least one parameter")
    if not all(isinstance(tensor, Tensor) for tensor in tensors):
        raise TypeError("Optimizer parameters must be Tensor objects")
    if len(set(tensors)) != len(tensors):
        raise ValueError("Each parameter must appear only once")
    return tensors


class SGD:
    """Apply a fixed learning rate to the gradient of each trainable tensor."""

    def __init__(self, parameters: Iterable[Tensor], learning_rate: float = 0.01) -> None:
        """Store the parameters and a finite, positive learning rate."""
        if not isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        self._parameters = _collect_parameters(parameters)
        self._learning_rate = learning_rate

    def zero_grad(self) -> None:
        """Clear the parameter gradients before the next backward pass."""
        for parameter in self._parameters:
            parameter.grad.fill(0.0)

    def step(self) -> None:
        """Subtract the scaled gradient from each parameter after backpropagation."""
        for parameter in self._parameters:
            parameter.data[...] -= self._learning_rate * parameter.grad


class Adam:
    """Scale parameter updates using bias-corrected estimates of gradient moments."""

    def __init__(
        self,
        parameters: Iterable[Tensor],
        learning_rate: float = 0.001,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
    ) -> None:
        """Initialize zero moments and validate the learning rate, decays, and epsilon."""
        if not isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if not (0 <= beta1 < 1 and 0 <= beta2 < 1):
            raise ValueError("beta1 and beta2 must be in [0, 1)")
        if not isfinite(epsilon) or epsilon <= 0:
            raise ValueError("epsilon must be finite and positive")
        self._parameters = _collect_parameters(parameters)
        self._learning_rate = learning_rate
        self._beta1 = beta1
        self._beta2 = beta2
        self._epsilon = epsilon
        self._steps = 0
        # Each parameter has its own running averages of gradients and squared gradients.
        self._first_moments = [np.zeros_like(parameter.data) for parameter in self._parameters]
        self._second_moments = [np.zeros_like(parameter.data) for parameter in self._parameters]

    def zero_grad(self) -> None:
        """Clear the parameter gradients and retain the moment estimates."""
        for parameter in self._parameters:
            parameter.grad.fill(0.0)

    def step(self) -> None:
        """Update the moments and apply the bias-corrected parameter step in place."""
        self._steps += 1
        # Moments start at zero, which biases the early estimates toward zero.
        first_moment_correction = 1.0 - self._beta1**self._steps
        second_moment_correction = 1.0 - self._beta2**self._steps
        for parameter, first_moment, second_moment in zip(
            self._parameters, self._first_moments, self._second_moments, strict=True
        ):
            gradient = parameter.grad
            first_moment *= self._beta1
            first_moment += (1.0 - self._beta1) * gradient
            second_moment *= self._beta2
            second_moment += (1.0 - self._beta2) * np.square(gradient)

            mean_gradient = first_moment / first_moment_correction
            mean_squared_gradient = second_moment / second_moment_correction
            # Epsilon keeps the denominator positive when the squared moment is zero.
            gradient_scale = np.sqrt(mean_squared_gradient) + self._epsilon
            update = self._learning_rate * mean_gradient / gradient_scale
            parameter.data[...] -= update
