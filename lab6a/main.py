import numpy as np

def softmax(z):
    e = np.exp(z - np.max(z, axis=0))
    return e / e.sum(axis=0)

def attention(x, wv, wk, wq, bv, bk, bq):
    v = wv @ x + bv[:, None]
    k = wk @ x + bk[:, None]
    q = wq @ x + bq[:, None]
    return v @ softmax(k.T @ q)

def derivatives(z):
    y = softmax(z)
    return np.diag(y * np.array([np.sum(np.delete(y, i)) for i in range(len(y))])) - (np.outer(y, y) - np.diag(y**2))

if __name__ == '__main__':
    # Проверка эквивариантности
    rng = np.random.default_rng(42)
    x = rng.normal(size=(3, 4))
    args = [rng.normal(size=(3, 3)) for _ in range(3)] + [rng.normal(size=3) for _ in range(3)]
    p = np.array([[0, 0, 1, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 1, 0, 0]])
    print('Максимальная разность:', np.max(np.abs(attention(x @ p, *args) - attention(x, *args) @ p)))
    # Матрица производных softmax
    z = np.array([-3, 1, 100, 5, -1])
    print('Значения softmax:', softmax(z))
    print('Матрица производных:')
    for row in derivatives(z):
        print(' '.join(f'{v:13.5e}' for v in row))
