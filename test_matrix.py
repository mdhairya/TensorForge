import unittest
import matrix as m


class Tests(unittest.TestCase):
    def test_shared(self):
        x = m.Matrix([[1, 2], [3, 4]])
        w = m.Matrix([[2], [-1]])
        out = x @ w
        self.assertEqual(out.shape, (2, 1))
        loss = out.total()
        loss.backward()
        self.assertEqual(loss.value, 2)
        self.assertEqual([r[0].grad for r in w.rows], [4, 6])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            m.Matrix([[1], []])
        with self.assertRaises(ValueError):
            m.Matrix([[1]]) @ m.Matrix([[1], [2]])
