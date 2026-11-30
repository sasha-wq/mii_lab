import unittest
import numpy as np
from random_matrices import spacings, wigner

class TestRandomMatrices(unittest.TestCase):
    def test_normal(self):
        # Проверка нормального ансамбля
        for n in [2, 4, 16]:
            s = spacings(n, 1000, 'normal', np.random.default_rng(42))
            self.assertEqual(len(s), 1000)
            self.assertAlmostEqual(s.mean(), 1)
            self.assertTrue(np.all(s >= 0))

    def test_binary(self):
        # Проверка дискретного ансамбля
        for n in [2, 4, 16]:
            s = spacings(n, 1000, 'binary', np.random.default_rng(42))
            self.assertEqual(len(s), 1000)
            self.assertAlmostEqual(s.mean(), 1)
            self.assertTrue(np.all(s >= 0))

    def test_wigner(self):
        self.assertEqual(wigner(0), 0)

if __name__ == '__main__':
    unittest.main()
