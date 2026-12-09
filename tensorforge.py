"""Scalar reverse-mode autodiff and an XOR example."""
from math import tanh
from random import Random


class Scalar:
    def __init__(self, value, edges=()):
        self.value = float(value)
        self.edges = edges
        self.grad = 0.0

    @staticmethod
    def lift(value):
        return value if isinstance(value, Scalar) else Scalar(value)

    def __add__(self, other):
        other = self.lift(other)
        return Scalar(self.value + other.value, ((self, 1), (other, 1)))

    __radd__ = __add__

    def __mul__(self, other):
        other = self.lift(other)
        return Scalar(self.value * other.value, ((self, other.value), (other, self.value)))

    __rmul__ = __mul__

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + -self.lift(other)

    def tanh(self):
        result = tanh(self.value)
        return Scalar(result, ((self, 1 - result * result),))

    def backward(self):
        """Accumulate a fresh backward pass into each reachable node's gradient."""
        order, visited = [], set()
        stack = [(self, False)]
        while stack:
            node, expanded = stack.pop()
            if expanded:
                order.append(node)
            elif node not in visited:
                visited.add(node)
                stack.append((node, True))
                stack.extend((parent, False) for parent, _ in node.edges)
        gradients = {self: 1.0}
        for node in reversed(order):
            gradient = gradients.get(node, 0.0)
            node.grad += gradient
            for parent, weight in node.edges:
                gradients[parent] = gradients.get(parent, 0.0) + gradient * weight


class Dense:
    def __init__(self, inputs, outputs, rng):
        self.weights = [[Scalar(rng.uniform(-1, 1)) for _ in range(inputs)]
                        for _ in range(outputs)]
        self.biases = [Scalar(0) for _ in range(outputs)]

    def __call__(self, values):
        if len(values) != len(self.weights[0]):
            raise ValueError("Input width does not match the layer")
        return [(sum(w * x for w, x in zip(row, values)) + bias).tanh()
                for row, bias in zip(self.weights, self.biases)]

    def parameters(self):
        return [w for row in self.weights for w in row] + self.biases


def xor(epochs=150):
    rng = Random(12)
    hidden, output = Dense(2, 4, rng), Dense(4, 1, rng)
    params = hidden.parameters() + output.parameters()
    samples = [((-1, -1), -1), ((-1, 1), 1), ((1, -1), 1), ((1, 1), -1)]

    def predict(x):
        return output(hidden(x))[0]

    for _ in range(epochs):
        loss = Scalar(0)
        for x, y in samples:
            error = predict(x) - y
            loss += error * error * 0.25
        loss.backward()
        for parameter in params:
            parameter.value -= 0.15 * parameter.grad
            parameter.grad = 0
    predictions = [predict(x).value for x, _ in samples]
    return predictions, sum((p - y) ** 2 for p, (_, y) in zip(predictions, samples)) / 4


if __name__ == "__main__":
    predictions, mse = xor()
    print("XOR predictions:", [round(value, 4) for value in predictions])
    print("Mean squared error:", round(mse, 6))
