import unittest
import numpy as np
from main import softmax, derivatives, attention

class TestAttention(unittest.TestCase):
    def test_softmax(self):
        self.assertAlmostEqual(softmax(np.array([1, 2, 3])).sum(), 1)
    def test_derivatives(self):
        z = np.array([1., 2., 3.])
        h = 1e-5
        numerical = np.column_stack([(softmax(z + h*d) - softmax(z - h*d))/(2*h) for d in np.eye(3)])
        np.testing.assert_allclose(derivatives(z), numerical, atol=1e-9)
    def test_permutation(self):
        x = np.array([[1., 2., 3.], [4., 5., 6.]])
        args = [np.eye(2)]*3 + [np.ones(2)]*3
        p = np.eye(3)[:, [2, 0, 1]]
        np.testing.assert_allclose(attention(x @ p, *args), attention(x, *args) @ p)

if __name__ == '__main__':
    unittest.main()
