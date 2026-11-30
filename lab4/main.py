from pathlib import Path
import numpy as np
import pandas as pd

def predict(X, w1, b1, w2, b2):
    return np.maximum(0, X @ w1 + b1) @ w2 + b2

def train(X, y, neurons, epsilon=0.0001, delta=0.1, decrease=False, max_iter=20000):
    rng = np.random.default_rng(42)
    w1 = rng.normal(0, 0.1, (X.shape[1], neurons))
    b1 = np.zeros(neurons)
    w2 = rng.normal(0, 0.1, neurons)
    b2 = 0.0
    for j in range(max_iter + 1):
        # Прямой проход и остатки L
        z = X @ w1 + b1
        h = np.maximum(0, z)
        L = y - h @ w2 - b2
        V = (z >= 0) * w2
        # Направление спуска
        db2 = L.sum()
        dw2 = h.T @ L
        db1 = (V * L[:, None]).sum(axis=0)
        dw1 = X.T @ (V * L[:, None])
        norm = np.sqrt(db2**2 + dw2 @ dw2 + db1 @ db1 + np.sum(dw1**2))
        if norm < delta or j == max_iter:
            break
        # Постоянная или убывающая скорость обучения
        step = epsilon / (1 + j / 5000) if decrease else epsilon
        w1 += step * dw1
        b1 += step * db1
        w2 += step * dw2
        b2 += step * db2
    return (w1, b1, w2, b2), j, norm

def metrics(y, predicted):
    mse = np.mean((y-predicted)**2)
    return mse, 1 - mse / np.var(y)

def main():
    data = pd.read_csv(Path(__file__).with_name('lipo.csv'))
    x = data.iloc[:, 2:].to_numpy()
    y = data['logP'].to_numpy()
    # Стандартизация регрессоров для устойчивости градиентного спуска
    X = (x - x.mean(axis=0)) / x.std(axis=0)
    A = np.column_stack((np.ones(len(y)), X))
    b = np.linalg.lstsq(A, y, rcond=None)[0]
    print('Линейная регрессия: MSE = %.6f, R² = %.6f' % metrics(y, A @ b))
    best = None
    for decrease in (False, True):
        print('\nУбывающая скорость' if decrease else '\nПостоянная скорость')
        for neurons in (2, 4, 8, 16, 32):
            params, j, norm = train(X, y, neurons, decrease=decrease)
            mse, r2 = metrics(y, predict(X, *params))
            status = 'сошёлся' if norm < 0.1 else 'достигнут предел итераций'
            print(f'{neurons:2} нейронов: {j:5} ит., {status}, норма = {norm:.5f}, MSE = {mse:.6f}, R² = {r2:.6f}')
            if best is None or mse < best[0]:
                best = (mse, params, neurons, decrease)
    # Средняя абсолютная чувствительность по стандартизованным входам
    w1, b1, w2, b2 = best[1]
    importance = np.mean(abs(((X @ w1 + b1 >= 0) * w2) @ w1.T), axis=0)
    print(f'\nЛучшая модель на обучающей выборке: {best[2]} нейронов, убывание скорости: {"да" if best[3] else "нет"}')
    for i in np.argsort(-importance):
        print(f'{data.columns[i+2]}: {importance[i]:.5f}')

if __name__ == '__main__':
    main()
