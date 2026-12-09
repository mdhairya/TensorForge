from math import tanh
import unittest

from tensorforge import Scalar, xor


class TensorForgeTests(unittest.TestCase):
    def test_central_difference_and_accumulation(self):
        x = Scalar(0.4)
        square = x * x
        objective = (square + square + x).tanh()
        objective.backward()
        h = 1e-5

        def evaluate(t):
            return tanh(2 * t * t + t)

        numerical = (evaluate(x.value + h) - evaluate(x.value - h)) / (2 * h)
        self.assertAlmostEqual(x.grad, numerical, places=8)
        objective.backward()
        self.assertAlmostEqual(x.grad, 2 * numerical, places=8)

    def test_deep_graph(self):
        x = Scalar(0)
        y = x
        for _ in range(2000):
            y = y + 1
        y.backward()
        self.assertEqual(x.grad, 1)

    def test_xor_converges(self):
        predictions, loss = xor()
        self.assertEqual([p > 0 for p in predictions], [False, True, True, False])
        self.assertLess(loss, 0.02)
