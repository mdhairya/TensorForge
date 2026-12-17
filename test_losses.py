import unittest
import losses as m


class Tests(unittest.TestCase):
    def test_extremes(self):
        for v, y, slope in [(1000, 0, 1), (-1000, 1, -1), (0, 1, -.5)]:
            x = m.Scalar(v)
            loss = m.binary_loss(x, y)
            loss.backward()
            self.assertEqual(x.grad, slope)
            self.assertTrue(m.math.isfinite(loss.value))

    def test_chain(self):
        x = m.Scalar(2)
        m.log(m.exp(x)).backward()
        self.assertAlmostEqual(x.grad, 1.)
        with self.assertRaises(ValueError):
            m.log(m.Scalar(0))
