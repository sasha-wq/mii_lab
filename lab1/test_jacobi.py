import unittest
import numpy as np
from jacobi_eigen import eigh

class TestJacobi(unittest.TestCase):
    def test_matrix(self):
        # Проверка собственных чисел матрицы 2*2
        A = [[2, 1], [1, 2]]
        w, V = eigh(A)
        self.assertAlmostEqual(w[0], 1)
        self.assertAlmostEqual(w[1], 3)

    def test_diagonal(self):
        A = [[5, 0], [0, -2]]
        w, V = eigh(A)
        self.assertEqual(list(w), [-2, 5])

    def test_vectors(self):
        # Сравнение с NumPy и проверка собственных векторов
        A = np.array([[4, 2, 1], [2, 3, 5], [1, 5, 2]])
        w, V = eigh(A)
        np.testing.assert_allclose(w, np.linalg.eigvalsh(A), atol=1e-5)
        np.testing.assert_allclose(A @ V, V * w, atol=1e-5)
        np.testing.assert_allclose(V.T @ V, np.eye(3), atol=1e-10)

    def test_empty(self):
        with self.assertRaises(ValueError):
            eigh([])

    def test_non_square(self):
        with self.assertRaises(ValueError):
            eigh([[1, 2]])

    def test_asymmetric(self):
        with self.assertRaises(ValueError):
            eigh([[1, 2], [3, 4]])

    def test_limit(self):
        with self.assertRaises(RuntimeError):
            eigh([[4, 2, 1], [2, 3, 5], [1, 5, 2]], eps=1e-25, max_sweeps=1)

    def test_zero(self):
        w, V = eigh([[0, 0], [0, 0]])
        self.assertEqual(list(w), [0, 0])

if __name__ == '__main__':
    unittest.main()
