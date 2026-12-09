"""Traverse the tensor computation graph and accumulate reverse-mode gradients."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

# Import Tensor only for type checking because it uses this module at runtime.
if TYPE_CHECKING:
    from .tensor import Tensor

FloatArray = NDArray[np.float64]


def _sum_to_shape(gradient: FloatArray, input_shape: tuple[int, ...]) -> FloatArray:
    """Undo broadcasting by summing gradient values along expanded axes."""
    # Broadcasting aligns trailing axes, so extra leading axes were added.
    while gradient.ndim > len(input_shape):
        gradient = gradient.sum(axis=0)

    # Sum axes expanded from size one and keep those axes in the input shape.
    for axis, size in enumerate(input_shape):
        if size == 1 and gradient.shape[axis] != 1:
            gradient = gradient.sum(axis=axis, keepdims=True)
    return gradient


def backpropagate(output: Tensor, seed: FloatArray) -> None:
    """Propagate the seed through the graph and accumulate gradients on its nodes."""
    topological_order: list[Tensor] = []
    seen: set[Tensor] = set()
    stack = [(output, False)]

    # Schedule a second visit that records the node after its parents.
    while stack:
        node, parents_processed = stack.pop()
        if parents_processed:
            topological_order.append(node)
        elif node not in seen:
            seen.add(node)
            stack.append((node, True))
            for parent in node._parents:
                stack.append((parent, False))

    # Sum contributions in this pass before adding them to each node's stored gradient.
    pending_gradients = {output: seed}
    for node in reversed(topological_order):
        upstream_gradient = pending_gradients.pop(node)
        node.grad += upstream_gradient

        # The callback returns one gradient per parent, in the same order.
        parent_gradients = node._backward(upstream_gradient)
        for parent, parent_gradient in zip(node._parents, parent_gradients, strict=True):
            parent_gradient = _sum_to_shape(parent_gradient, parent.data.shape)
            pending_gradients[parent] = pending_gradients.get(parent, 0.0) + parent_gradient
