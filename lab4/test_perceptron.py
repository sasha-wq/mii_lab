import unittest
import numpy as np
from main import predict, train

class TestPerceptron(unittest.TestCase):
    def test_relu(self):
        X = np.array([[-1.], [2.]])
        result = predict(X, np.array([[1.]]), np.array([0.]), np.array([2.]), 1)
        np.testing.assert_allclose(result, [1, 5])

    def test_training(self):
        X = np.arange(5).reshape(-1, 1) / 4
        y = 2 * X[:, 0] + 1
        params, j, norm = train(X, y, 4, epsilon=0.01, max_iter=5000)
        self.assertLess(np.mean((y-predict(X, *params))**2), 0.02)

if __name__ == '__main__':
    unittest.main()
