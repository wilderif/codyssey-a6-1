"""Compare reverse-mode gradients with central differences on small test cases."""

from __future__ import annotations

import operator
import sys
from pathlib import Path
from typing import Callable

import numpy as np
from numpy.typing import ArrayLike

# Direct script execution puts scripts/ on the import path.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.autograd import FloatArray
from src.layer import Linear, ReLU, Sigmoid, Softmax
from src.loss import cross_entropy
from src.tensor import Tensor

EPSILON = 1e-5
TOLERANCE = 1e-7


def numerical_gradients(
    objective: Callable[..., float], *inputs: ArrayLike
) -> tuple[FloatArray, ...]:
    """Estimate a scalar objective's gradient for each input using float64 copies.

    The objective should read its input arrays without modifying them.
    """
    if not inputs:
        raise ValueError("At least one input is required")

    values = [np.array(value, dtype=np.float64) for value in inputs]
    gradients: list[FloatArray] = []
    for value in values:
        if value.size == 0:
            raise ValueError("Each input must contain at least one value")

        gradient = np.empty_like(value)
        # Perturb one coordinate at a time while keeping all others fixed.
        for index in np.ndindex(value.shape):
            original = value[index]
            value[index] = original + EPSILON
            objective_plus = objective(*values)
            value[index] = original - EPSILON
            objective_minus = objective(*values)
            value[index] = original
            gradient[index] = (objective_plus - objective_minus) / (2 * EPSILON)
        gradients.append(gradient)
    return tuple(gradients)


def relative_difference(analytic: FloatArray, numerical: FloatArray) -> float:
    """Return the L2 difference divided by the sum of the two gradient norms."""
    if analytic.shape != numerical.shape:
        raise ValueError("Gradient shapes must match")
    if not np.isfinite(analytic).all() or not np.isfinite(numerical).all():
        return float("inf")

    # A common scale cancels in the ratio and keeps the norms in range.
    scale = max(
        np.max(np.abs(analytic), initial=0.0),
        np.max(np.abs(numerical), initial=0.0),
    )
    if scale == 0.0:
        return 0.0
    analytic = analytic / scale
    numerical = numerical / scale
    difference = np.linalg.norm(analytic - numerical)
    sum_of_norms = np.linalg.norm(analytic) + np.linalg.norm(numerical)
    return float(difference / sum_of_norms)


def check_gradients(
    forward: Callable[..., Tensor],
    *inputs: ArrayLike,
    output_gradient: ArrayLike | None = None,
) -> tuple[float, ...]:
    """Return one relative difference per input to a deterministic forward function.

    The objective is the sum of the output weighted by output_gradient. Omit
    the weights to sum all output elements.
    """
    input_tensors = [Tensor(value) for value in inputs]
    output = forward(*input_tensors)
    if output_gradient is None:
        output_weights = np.ones_like(output.data)
    else:
        output_weights = np.asarray(output_gradient, dtype=np.float64)
    output.backward(output_weights)

    def objective(*values: FloatArray) -> float:
        """Recompute the weighted output sum from the perturbed input arrays."""
        perturbed_inputs = [Tensor(value) for value in values]
        perturbed_output = forward(*perturbed_inputs)
        if perturbed_output.data.shape != output_weights.shape:
            raise ValueError("Forward output shape changed after perturbing an input")
        return float(np.sum(perturbed_output.data * output_weights))

    input_values = [tensor.data for tensor in input_tensors]
    numerical = numerical_gradients(objective, *input_values)
    return tuple(
        relative_difference(tensor.grad, gradient)
        for tensor, gradient in zip(input_tensors, numerical, strict=True)
    )


def _linear(inputs: Tensor, weights: Tensor, bias: Tensor) -> Tensor:
    """Use the supplied tensors so the layer's input, weight, and bias are checked."""
    layer = Linear(*weights.data.shape, initialization="zero")
    layer.weight = weights
    layer.bias = bias
    return layer(inputs)


def _shared_graph(value: Tensor) -> Tensor:
    """Reuse an intermediate so reverse-mode gradients must accumulate."""
    square = value * value
    return square * (square + value)


def _classification_loss(logits: Tensor) -> Tensor:
    """Evaluate mean cross-entropy on two samples with different classes."""
    return cross_entropy(logits, [0, 2])


def main() -> int:
    """Run the gradient tests and return a nonzero exit code on failure."""
    left = [[0.7], [-0.4]]
    right = [1.2, -1.6, 0.9]
    elementwise_seed = [[0.8, -0.3, 0.5], [-0.2, 0.6, 1.1]]
    matrix = [[0.6, 0.9, -0.2], [-0.3, 0.4, 0.8]]
    weights = [[1.1, -0.7], [-0.5, 0.3], [0.2, 0.6]]
    matrix_seed = [[0.7, -0.4], [0.2, 0.8]]

    cases: list[tuple[str, Callable[..., Tensor], tuple[ArrayLike, ...], ArrayLike | None]] = [
        ("Addition with broadcasting", operator.add, (left, right), elementwise_seed),
        ("Subtraction with broadcasting", operator.sub, (left, right), elementwise_seed),
        ("Multiplication with broadcasting", operator.mul, (left, right), elementwise_seed),
        ("Division with broadcasting", operator.truediv, (left, right), elementwise_seed),
        ("Matrix multiplication", operator.matmul, (matrix, weights), matrix_seed),
        ("Vector dot product", operator.matmul, ([0.6, -0.9], [-0.4, 0.3]), None),
        ("Linear", _linear, (matrix, weights, [0.4, -0.1]), matrix_seed),
        ("ReLU", ReLU(), (matrix,), elementwise_seed),
        ("Sigmoid", Sigmoid(), (matrix,), elementwise_seed),
        ("Softmax", Softmax(), (matrix,), elementwise_seed),
        ("Cross-entropy", _classification_loss, (matrix,), 1.7),
        ("Shared intermediate", _shared_graph, (0.6,), None),
    ]
    maximum = 0.0
    for name, forward, inputs, seed in cases:
        error = max(check_gradients(forward, *inputs, output_gradient=seed))
        maximum = max(maximum, error)
        status = "PASS" if error < TOLERANCE else "FAIL"
        print(f"[{status}] {name} | max relative difference {error:.3e}")

    if maximum >= TOLERANCE:
        print(f"Gradient checks failed | maximum {maximum:.3e} >= {TOLERANCE:.0e}")
        return 1
    print(f"All gradient checks passed | maximum {maximum:.3e} < {TOLERANCE:.0e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
