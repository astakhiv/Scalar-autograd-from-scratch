from __future__ import annotations

import math
import random
from collections.abc import Sequence


class Value:
    def __init__(self, value: float, _children: tuple[Value, ...] = ()) -> None:
        self.value = value
        self.grad = 0
        self._backward = lambda: None
        self._children = _children

    def __repr__(self) -> str:
        return f"{self.value}"

    def __add__(self, other: Value | float) -> Value:
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.value + other.value, (self, other))

        def _backward():
            self.grad += out.grad
            other.grad += out.grad

        out._backward = _backward

        return out

    def __radd__(self, other: Value | float) -> Value:
        return self + other

    def __sub__(self, other: Value | float) -> Value:
        return self + (-1) * other

    def __rsub__(self, other: Value | float) -> Value:
        return -1 * (self - other)

    def __mul__(self, other: Value | float) -> Value:
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.value * other.value, (self, other))

        def _backward():
            self.grad += other.value * out.grad
            other.grad += self.value * out.grad

        out._backward = _backward

        return out

    def __rmul__(self, other: Value | float) -> Value:
        return self * other

    def __neg__(self) -> Value:
        return -1 * self

    def exp(self) -> Value:
        out = Value(math.exp(self.value), (self,))

        def _backward():
            self.grad += out.value * out.grad

        out._backward = _backward

        return out

    def __pow__(self, k: float) -> Value:
        assert isinstance(k, int | float)
        out = Value(self.value**k, (self,))

        def _backward():
            self.grad += k * (self.value ** (k - 1)) * out.grad

        out._backward = _backward

        return out

    def __truediv__(self, other: Value | float) -> Value:
        return self * (other**-1)

    def __rtruediv__(self, other: Value | float) -> Value:
        return other * (self**-1)

    def tanh(self) -> Value:
        t = math.tanh(self.value)
        out = Value(t, (self,))

        def _backward():
            self.grad += (1 - t**2) * out.grad

        out._backward = _backward
        return out

    def backward(self) -> None:
        topo = []
        visited = set()

        def topo_sort(node):
            visited.add(node)

            for child in node._children:
                if child not in visited:
                    topo_sort(child)
            topo.append(node)

        self.grad = 1
        topo_sort(self)
        for node in reversed(topo):
            node._backward()


class Neuron:
    def __init__(self, nin: int) -> None:
        self.w = [Value(random.uniform(-1, 1)) for _ in range(nin)]
        self.b = Value(random.uniform(-1, 1))

    def __call__(self, x: Sequence[Value | float]) -> Value:
        return sum((w_i * x_i for w_i, x_i in zip(self.w, x)), self.b).tanh()

    def parameters(self) -> list[Value]:
        return self.w + [self.b]


class Layer:
    def __init__(self, nin: int, nout: int) -> None:
        self.neurons = [Neuron(nin) for _ in range(nout)]

    def __call__(self, x: Sequence[Value | float]) -> list[Value]:
        return [n(x) for n in self.neurons]

    def parameters(self) -> list[Value]:
        return [p for n in self.neurons for p in n.parameters()]


class MLP:
    def __init__(self, nin: int, layers: list[int]) -> None:
        all_layers = [nin] + layers

        self.layers = [Layer(n1, n2) for n1, n2 in zip(all_layers, layers)]

    def __call__(self, x: Sequence[Value | float]) -> list[Value]:
        out = self.layers[0](x)
        for layer in self.layers[1:]:
            out = layer(out)

        return out

    def parameters(self) -> list[Value]:
        return [p for l in self.layers for p in l.parameters()]

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.grad = 0
