import unittest
import mymathlib as m


class TestVectors(unittest.TestCase):
    def test_dot(self):
        v1 = m.algebra.Vector(1, 2, 3)
        v2 = m.algebra.Vector(4, 5, 6)
        self.assertEqual(v1.dot(v2), 32.0)

    def test_norm(self):
        self.assertAlmostEqual(m.algebra.Vector(3, 4).norm(), 5.0)


class TestMatrices(unittest.TestCase):
    def test_det(self):
        A = m.algebra.Matrix([[1, 2], [3, 4]])
        self.assertAlmostEqual(A.determinant(), -2.0)

    def test_inverse(self):
        A = m.algebra.Matrix([[4, 7], [2, 6]])
        I = A * A.inverse()
        self.assertAlmostEqual(I[0][0], 1.0, places=6)
        self.assertAlmostEqual(I[0][1], 0.0, places=6)


if __name__ == "__main__":
    unittest.main()
