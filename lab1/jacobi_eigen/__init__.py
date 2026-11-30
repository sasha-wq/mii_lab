import numpy as np
import math

def eigh(matrix, eps=1e-12, max_sweeps=100):
    """Вычисляет собственные числа и векторы методом Якоби"""
    if np.iscomplexobj(matrix):
        raise ValueError('Матрица должна быть действительной')
    try:
        a = np.array(matrix, dtype=float, copy=True)
    except (ValueError, TypeError, OverflowError) as error:
        raise ValueError('Не удалось преобразовать матрицу') from error
    if a.ndim != 2 or a.shape[0] != a.shape[1] or not len(a) or not np.isfinite(a).all():
        raise ValueError('Нужна непустая квадратная матрица с конечными элементами')
    if not np.array_equal(a, a.T):
        raise ValueError('Матрица должна быть симметричной')
    if not 0 < eps < 1 or not isinstance(max_sweeps, int) or max_sweeps < 1:
        raise ValueError('Некорректная точность или число обходов')

    n = len(a)
    v = np.eye(n)
    # Масштабирование матрицы
    scale = np.max(np.abs(a))
    if scale == 0:
        return np.zeros(n), v
    a /= scale

    for sweep in range(max_sweeps + 1):
        # Проверка суммы квадратов недиагональных элементов
        if 2 * np.sum(np.triu(a, 1)**2) < eps:
            order = np.argsort(a.diagonal())
            return a.diagonal()[order] * scale, v[:, order]
        if sweep == max_sweeps:
            break
        # Обход верхнего треугольника матрицы
        for p in range(n - 1):
            for q in range(p + 1, n):
                b = a[p, q]
                if abs(b) < math.sqrt(eps) / (2 * n):
                    continue
                # Вычисление тангенса, косинуса и синуса угла поворота
                C = (a[q, q] - a[p, p]) / (2 * b)
                t = 1 / (abs(C) + math.hypot(C, 1))
                if C < 0:
                    t = -t
                c = 1 / math.sqrt(1 + t*t)
                s = t * c
                # Обновление элементов строк и столбцов
                for r in range(n):
                    if r != p and r != q:
                        x = a[r, p]
                        y = a[r, q]
                        a[r, p] = a[p, r] = c*x - s*y
                        a[r, q] = a[q, r] = s*x + c*y
                a[p, p] -= b*t
                a[q, q] += b*t
                a[p, q] = a[q, p] = 0
                # Обновление собственных векторов
                x = v[:, p].copy()
                y = v[:, q].copy()
                v[:, p] = c*x - s*y
                v[:, q] = s*x + c*y
    raise RuntimeError('Метод Якоби не сошёлся за заданное число обходов')
