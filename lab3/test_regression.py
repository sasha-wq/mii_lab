import unittest
import numpy as np
from main import regression

class TestRegression(unittest.TestCase):
    def test_coefficients(self):
        X = np.column_stack((np.ones(5), np.arange(5)))
        y = 2 + 3 * X[:, 1]
        b, e, s2, r2, interval = regression(X, y)
        np.testing.assert_allclose(b, [2, 3])
        np.testing.assert_allclose(e, 0, atol=1e-10)
        self.assertAlmostEqual(r2, 1)

    def test_residuals(self):
        X = np.column_stack((np.ones(5), np.arange(5)))
        y = np.array([1, 3, 2, 5, 6])
        b, e, s2, r2, interval = regression(X, y)
        np.testing.assert_allclose(X.T @ e, 0, atol=1e-10)
        self.assertAlmostEqual(s2, e @ e / 3)
        self.assertTrue(np.all(interval > 0))

if __name__ == '__main__':
    unittest.main()
