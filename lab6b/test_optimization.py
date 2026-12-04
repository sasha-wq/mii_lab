import unittest
import numpy as np
from main import f, golden, gradient, train, loss, x, y

class TestOptimization(unittest.TestCase):
    def test_minimum(self):
        z = golden(.35, .65)
        self.assertAlmostEqual(z, .38032153, places=6)
        self.assertLess(f(z), f(.35))

    def test_gradient(self):
        g = gradient(np.array([1., 0.]), np.array([2.]), np.array([3.]), 1)
        np.testing.assert_allclose(g, [-4, -2], atol=1e-8)

    def test_training(self):
        for method, batch in [('ГС', 12), ('СГС', 3), ('Нестеров', 3), ('Adam', 3)]:
            w = train(1, method, batch, epochs=100)
            self.assertLess(loss(w, x, y, 1), loss(np.array([.2, .5]), x, y, 1))

if __name__ == '__main__':
    unittest.main()
