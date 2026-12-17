import unittest
import graph as m


class Tests(unittest.TestCase):
    def test_shared(self):
        x = m.Scalar(3)
        y = x*x
        y.backward()
        text = m.dot(y)
        self.assertEqual(text.count("n1 -> n0"), 2)
        self.assertEqual(text.count("value=3 grad=6"), 1)
        self.assertEqual(text, m.dot(y))

    def test_deep(self):
        x = m.Scalar(1)
        for _ in range(1200):
            x = x.tanh()
        self.assertEqual(m.dot(x).count(" -> "), 1200)
