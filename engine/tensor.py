"""NumPy-backed tensors with gradient propagation."""
import numpy as np
from .autograd import backward


def unbroadcast(gradient, shape):
    while gradient.ndim > len(shape):
        gradient = gradient.sum(axis=0)
    for axis, dimension in enumerate(shape):
        if dimension == 1 and gradient.shape[axis] != 1:
            gradient = gradient.sum(axis=axis, keepdims=True)
    return gradient.reshape(shape)


class Tensor:
    __array_priority__ = 1000

    def __init__(self, data, requires_grad=False):
        self.data = np.asarray(data, dtype=np.float64)
        self.requires_grad = requires_grad
        self.grad = None
        self._parents = ()
        self._backward = lambda gradient: ()

    @staticmethod
    def operation(data, *dependencies):
        active = tuple((parent, rule) for parent, rule in dependencies if parent.requires_grad)
        result = Tensor(data, bool(active))
        result._parents = tuple(parent for parent, _ in active)
        result._backward = lambda gradient: (
            (parent, unbroadcast(rule(gradient), parent.data.shape)) for parent, rule in active
        )
        return result

    @staticmethod
    def as_tensor(value):
        return value if isinstance(value, Tensor) else Tensor(value)

    def backward(self, gradient=None):
        backward(self, gradient)

    def __add__(self, other):
        other = self.as_tensor(other)
        return self.operation(self.data + other.data, (self, lambda g: g), (other, lambda g: g))

    __radd__ = __add__

    def __neg__(self):
        return self.operation(-self.data, (self, lambda g: -g))

    def __sub__(self, other):
        return self + -self.as_tensor(other)

    def __rsub__(self, other):
        return self.as_tensor(other) - self

    def __mul__(self, other):
        other = self.as_tensor(other)
        return self.operation(self.data * other.data, (self, lambda g: g * other.data),
                              (other, lambda g: g * self.data))

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = self.as_tensor(other)
        return self.operation(self.data / other.data, (self, lambda g: g / other.data),
                              (other, lambda g: -g * self.data / other.data**2))

    def __rtruediv__(self, other):
        return self.as_tensor(other) / self

    def __matmul__(self, other):
        other = self.as_tensor(other)
        if self.data.ndim == 0 or other.data.ndim == 0:
            raise ValueError("Matrix multiplication requires at least one dimension per operand.")
        left = self.data[None, :] if self.data.ndim == 1 else self.data
        right = other.data[:, None] if other.data.ndim == 1 else other.data

        def expand(g):
            if other.data.ndim == 1:
                g = np.expand_dims(g, -1)
            if self.data.ndim == 1:
                g = np.expand_dims(g, -2)
            return g

        def left_gradient(g):
            result = expand(g) @ np.swapaxes(right, -1, -2)
            return result.squeeze(-2) if self.data.ndim == 1 else result

        def right_gradient(g):
            result = np.swapaxes(left, -1, -2) @ expand(g)
            return result.squeeze(-1) if other.data.ndim == 1 else result

        return self.operation(self.data @ other.data, (self, left_gradient), (other, right_gradient))

    def __rmatmul__(self, other):
        return self.as_tensor(other) @ self

    def sum(self, axis=None, keepdims=False):
        def gradient(g):
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)
            return np.broadcast_to(g, self.data.shape)
        return self.operation(self.data.sum(axis=axis, keepdims=keepdims), (self, gradient))

    def mean(self):
        return self.sum() / self.data.size
