from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t, shapiro, f

def regression(X, y):
    # Нормальные уравнения МНК
    b = np.linalg.solve(X.T @ X, X.T @ y)
    e = y - X @ b
    n, k = X.shape
    s2 = e @ e / (n - k)
    r2 = 1 - (e @ e) / np.sum((y - y.mean()) ** 2)
    se = np.sqrt(s2 * np.diag(np.linalg.inv(X.T @ X)))
    interval = t.ppf(0.975, n - k) * se
    return b, e, s2, r2, interval

def main():
    data = pd.read_csv(Path(__file__).with_name('lipo.csv'))
    x = data.iloc[:, 2:].to_numpy()
    y = data['logP'].to_numpy()
    X = np.column_stack((np.ones(len(y)), x))
    b, e, s2, r2, interval = regression(X, y)
    names = ['b0'] + list(data.columns[2:])
    print(f'Наблюдений: {len(y)}, коэффициентов: {len(b)}')
    print('Коэффициент       Оценка       Нижняя       Верхняя')
    for name, value, d in zip(names, b, interval):
        print(f'{name:12} {value:12.5f} {value-d:12.5f} {value+d:12.5f}')
    print('\nМНК-остатки:')
    for name, value in zip(data.iloc[:, 0], e):
        print(f'{name}: {value:.5f}')
    print(f'Дисперсия ошибки: {s2:.6f}')
    print(f'Стандартная ошибка: {np.sqrt(s2):.6f}')
    print(f'R²: {r2:.6f}')
    print(f'Ранг матрицы: {np.linalg.matrix_rank(X)}')
    print(f'p-критерий Шапиро - Уилка: {shapiro(e).pvalue:.6f}')
    # Проверка неоднородности дисперсии по вспомогательной регрессии
    q = e ** 2
    qhat = X @ np.linalg.lstsq(X, q, rcond=None)[0]
    r2_aux = 1 - np.sum((q-qhat)**2)/np.sum((q-q.mean())**2)
    statistic = (r2_aux / (X.shape[1]-1)) / ((1-r2_aux)/(len(y)-X.shape[1]))
    print(f'p-критерий F для квадратов остатков: {f.sf(statistic, X.shape[1]-1, len(y)-X.shape[1]):.6f}')
    print('Вклад регрессоров (|b| × стандартное отклонение):')
    for i in np.argsort(-abs(b[1:] * x.std(axis=0))):
        print(f'{names[i+1]}: {abs(b[i+1]*x.std(axis=0)[i]):.5f}')

if __name__ == '__main__':
    main()
