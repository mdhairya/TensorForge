import unittest
import broadcast as m


class Tests(unittest.TestCase):
    def test_outer(self):
        from operator import mul

        def loss(x):
            rows = m.broadcast([[x], [m.Scalar(2)]],
                               [[m.Scalar(3), m.Scalar(-1)]], mul)
            return sum(v.tanh() for row in rows for v in row)

        x = m.Scalar(.2)
        loss(x).backward()
        diff = loss(m.Scalar(.20001)).value - loss(m.Scalar(.19999)).value
        self.assertAlmostEqual(x.grad, diff/2e-5)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            m.broadcast([[m.Scalar(1)]]*2, [[m.Scalar(1)]]*3)
