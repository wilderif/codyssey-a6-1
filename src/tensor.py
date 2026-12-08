"""Store tensor data and define the forward and backward rules for NumPy operations."""

from __future__ import annotations

from typing import Callable

import numpy as np
from numpy.typing import ArrayLike

from .autograd import FloatArray, backpropagate


class Tensor:
    """A NumPy array with gradients accumulated by reverse-mode autodiff."""

    # Let reflected Tensor operators handle expressions with NumPy arrays on the left.
    __array_priority__ = 1000

    def __init__(self, data: ArrayLike) -> None:
        """Create a leaf tensor with independent float64 data and zero gradients."""
        self.data: FloatArray = np.array(data, dtype=np.float64)
        self.grad: FloatArray = np.zeros_like(self.data)
        # Leaf tensors have no inputs, so their callback returns no contributions.
        self._parents: tuple[Tensor, ...] = ()
        self._backward: Callable[[FloatArray], tuple[FloatArray, ...]] = lambda gradient: ()

    @staticmethod
    def _from_operation(
        data: ArrayLike,
        parents: tuple[Tensor, ...],
        backward: Callable[[FloatArray], tuple[FloatArray, ...]],
    ) -> Tensor:
        """Link a result to its inputs and a callback that returns gradients in input order."""
        result = Tensor(data)
        result._parents = parents
        result._backward = backward
        return result

    def backward(self, gradient: ArrayLike | None = None) -> None:
        """Accumulate gradients from this output throughout its computation graph.

        A supplied gradient must match the output shape. A single-element output
        can use an implicit gradient of one.
        """
        if gradient is None:
            if self.data.size != 1:
                raise ValueError("backward() requires an explicit gradient unless the output has one element")
            seed = np.ones_like(self.data)
        else:
            # Copy the seed because callers may pass a gradient this pass updates.
            seed = np.array(gradient, dtype=np.float64)
            if seed.shape != self.data.shape:
                raise ValueError(f"Expected gradient shape {self.data.shape}, got {seed.shape}")

        backpropagate(self, seed)

    def __add__(self, other: Tensor | ArrayLike) -> Tensor:
        """Add two operands elementwise with NumPy broadcasting."""
        right = _as_tensor(other)

        def backward(gradient: FloatArray) -> tuple[FloatArray, FloatArray]:
            """Pass the same gradient to both inputs because both derivatives are one."""
            return gradient, gradient

        return self._from_operation(self.data + right.data, (self, right), backward)

    def __radd__(self, other: ArrayLike) -> Tensor:
        """Add a scalar or array on the left."""
        return self + other

    def __sub__(self, other: Tensor | ArrayLike) -> Tensor:
        """Subtract the right operand elementwise with NumPy broadcasting."""
        right = _as_tensor(other)

        def backward(gradient: FloatArray) -> tuple[FloatArray, FloatArray]:
            """Use a derivative of one for the left input and minus one for the right."""
            return gradient, -gradient

        return self._from_operation(self.data - right.data, (self, right), backward)

    def __rsub__(self, other: ArrayLike) -> Tensor:
        """Subtract this tensor from a scalar or array on the left."""
        return _as_tensor(other) - self

    def __mul__(self, other: Tensor | ArrayLike) -> Tensor:
        """Multiply two operands elementwise with NumPy broadcasting."""
        right = _as_tensor(other)
        left_data, right_data = self.data, right.data

        def backward(gradient: FloatArray) -> tuple[FloatArray, FloatArray]:
            """Scale each input's gradient by the value of the other input."""
            return gradient * right_data, gradient * left_data

        return self._from_operation(left_data * right_data, (self, right), backward)

    def __rmul__(self, other: ArrayLike) -> Tensor:
        """Multiply by a scalar or array on the left."""
        return self * other

    def __truediv__(self, other: Tensor | ArrayLike) -> Tensor:
        """Divide by the right operand elementwise with NumPy broadcasting."""
        right = _as_tensor(other)
        denominator = right.data
        quotient = self.data / denominator

        def backward(gradient: FloatArray) -> tuple[FloatArray, FloatArray]:
            """Apply the partial derivatives of the quotient to both inputs."""
            numerator_gradient = gradient / denominator
            # For a / b, reusing the quotient gives d(a / b)/db = -(a / b) / b.
            denominator_gradient = -(gradient * quotient) / denominator
            return numerator_gradient, denominator_gradient

        return self._from_operation(quotient, (self, right), backward)

    def __rtruediv__(self, other: ArrayLike) -> Tensor:
        """Divide a scalar or array on the left by this tensor."""
        return _as_tensor(other) / self

    def __matmul__(self, other: Tensor | ArrayLike) -> Tensor:
        """Multiply vectors, matrices, or batches using NumPy's matmul shapes."""
        right = _as_tensor(other)
        left_data, right_data = self.data, right.data
        left_is_vector = left_data.ndim == 1
        right_is_vector = right_data.ndim == 1

        # Promote vectors to row or column matrices for the gradient formulas.
        if left_is_vector:
            left_data = left_data[np.newaxis, :]
        if right_is_vector:
            right_data = right_data[:, np.newaxis]

        data = left_data @ right_data
        matrix_shape = data.shape
        # Remove the axes introduced for vector inputs to match NumPy's output.
        if left_is_vector:
            data = data.squeeze(axis=-2)
        if right_is_vector:
            data = data.squeeze(axis=-1)

        def backward(gradient: FloatArray) -> tuple[FloatArray, FloatArray]:
            """Multiply by the other input's transpose to find each gradient."""
            # Restore matrix axes for the calculation and leave batch axes in place.
            matrix_gradient = gradient.reshape(matrix_shape)
            left_gradient = matrix_gradient @ right_data.swapaxes(-1, -2)
            right_gradient = left_data.swapaxes(-1, -2) @ matrix_gradient
            if left_is_vector:
                left_gradient = left_gradient.squeeze(axis=-2)
            if right_is_vector:
                right_gradient = right_gradient.squeeze(axis=-1)
            return left_gradient, right_gradient

        return self._from_operation(data, (self, right), backward)

    def __rmatmul__(self, other: ArrayLike) -> Tensor:
        """Perform matrix multiplication with an array on the left."""
        return _as_tensor(other) @ self


def _as_tensor(data: Tensor | ArrayLike) -> Tensor:
    """Reuse graph nodes and wrap other operands as leaf tensors."""
    if isinstance(data, Tensor):
        return data
    return Tensor(data)
