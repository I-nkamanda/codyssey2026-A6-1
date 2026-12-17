"""Reverse-mode traversal for a dynamically constructed computation graph."""
import numpy as np


def backward(output, gradient=None):
    if not output.requires_grad:
        raise ValueError("The output does not track gradients.")
    if gradient is None:
        if output.data.size != 1:
            raise ValueError("A non-scalar output requires an explicit gradient.")
        gradient = np.ones_like(output.data)
    gradient = np.asarray(gradient, dtype=float)
    if gradient.shape != output.data.shape:
        raise ValueError("Gradient shape must match the output shape.")

    order, visited = [], set()
    stack = [(output, False)]
    while stack:
        node, expanded = stack.pop()
        if expanded:
            order.append(node)
        elif node not in visited:
            visited.add(node)
            stack.append((node, True))
            stack.extend((parent, False) for parent in node._parents)
    pending = {output: gradient}
    for node in reversed(order):
        value = pending.pop(node, None)
        if value is None:
            continue
        node.grad = value.copy() if node.grad is None else node.grad + value
        for parent, contribution in node._backward(value):
            pending[parent] = pending[parent] + contribution if parent in pending else contribution
