"""Traverse the tensor computation graph and accumulate reverse-mode gradients."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

# Import Tensor only for type checking because it uses this module at runtime.
if TYPE_CHECKING:
    from .tensor import Tensor

FloatArray = NDArray[np.float64]


def _sum_to_shape(gradient: FloatArray, shape: tuple[int, ...]) -> FloatArray:
    """Undo broadcasting by summing gradient values along expanded axes."""
    # Broadcasting aligns trailing axes, so extra leading axes were added.
    while gradient.ndim > len(shape):
        gradient = gradient.sum(axis=0)

    # Sum axes expanded from size one and keep those axes in the input shape.
    for axis, size in enumerate(shape):
        if size == 1 and gradient.shape[axis] != 1:
            gradient = gradient.sum(axis=axis, keepdims=True)
    return gradient


def backpropagate(output: Tensor, seed: FloatArray) -> None:
    """Propagate the seed through the graph and accumulate gradients on its nodes."""
    order: list[Tensor] = []
    visited: set[Tensor] = set()
    stack = [(output, False)]

    # Record each node after its parents so reversing the order visits results first.
    while stack:
        node, expanded = stack.pop()
        if expanded:
            order.append(node)
        elif node not in visited:
            visited.add(node)
            stack.append((node, True))
            stack.extend((parent, False) for parent in node._parents)

    # Keep this pass's gradients separate so repeated calls accumulate once.
    gradients = {output: seed}
    for node in reversed(order):
        gradient = gradients.pop(node)
        node.grad += gradient
        for parent, contribution in zip(node._parents, node._backward(gradient), strict=True):
            contribution = _sum_to_shape(contribution, parent.data.shape)
            # Shared inputs receive the sum of contributions from all paths.
            gradients[parent] = gradients.get(parent, 0.0) + contribution
