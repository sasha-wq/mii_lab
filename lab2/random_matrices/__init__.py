import numpy as np

def spacings(n, count, kind, rng):
    """Возвращает нормированные расстояния между центральными собственными числами"""
    if n < 2 or count < 1:
        raise ValueError('Некорректный размер или число матриц')
    # Генерация случайных матриц
    if kind == 'normal':
        a = rng.normal(size=(count, n, n))
    elif kind == 'binary':
        a = rng.choice([-1., 1.], size=(count, n, n))
    else:
        raise ValueError('Неизвестное распределение')
    gaps = []
    k = n // 2 - 1
    for matrix in a:
        # Симметризация матрицы и вычисление собственных чисел
        b = matrix + matrix.T
        w = np.linalg.eigvalsh(b)
        gaps.append(w[k + 1] - w[k])
    # Нормировка расстояний
    gaps = np.array(gaps)
    if gaps.mean() <= 0:
        raise ValueError('Среднее расстояние равно нулю')
    return gaps / gaps.mean()

def wigner(s):
    s = np.asarray(s)
    return np.pi * s / 2 * np.exp(-np.pi * s**2 / 4)
