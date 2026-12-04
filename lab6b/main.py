import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

x = np.array([.03, .19, .34, .46, .78, .81, 1.08, 1.18, 1.39, 1.60, 1.65, 1.90])
y = np.array([.67, .85, 1.05, 1., 1.40, 1.50, 1.30, 1.54, 1.55, 1.68, 1.73, 1.60])

def f(z):
    return 1 - .5*np.exp(-10*(z-.65)**2) - .45*np.exp(-50*(z-.35)**2)

def golden(a, b, tol=1e-8):
    r = (np.sqrt(5)-1)/2
    while b-a > tol:
        c, d = b-r*(b-a), a+r*(b-a)
        if f(c) < f(d):
            b = d
        else:
            a = c
    return (a+b)/2

def predict(x, w, model):
    if model == 1:
        return w[0]*x+w[1]
    if model == 2:
        return w[0]*x*x+w[1]*x+w[2]
    return np.maximum(0, w[4]*np.maximum(0, w[0]*x+w[1]) + w[5]*np.maximum(0, w[2]*x+w[3])+w[6])

def penalty(w, model):
    indices = {1: [0], 2: [0, 1], 3: [0, 2, 4, 5]}[model]
    return np.sum(w[indices]**2)

def loss(w, x, y, model, lam=0):
    return np.sum((y-predict(x, w, model))**2)+lam*penalty(w, model)

def gradient(w, x, y, model, lam=0):
    h = 1e-5
    g = np.zeros_like(w)
    for i in range(len(w)):
        d = np.zeros_like(w)
        d[i] = h
        g[i] = (loss(w+d, x, y, model, lam)-loss(w-d, x, y, model, lam))/(2*h)
    return g

def train(model, method, batch, lam=0, epochs=600):
    # Одинаковые начальные параметры для сравнения методов
    w = np.array({1: [.2, .5], 2: [.1, .2, .5], 3: [1., .2, 1., -.8, .5, -.2, .5]}[model])
    rng = np.random.default_rng(42)
    m = np.zeros_like(w)
    v = np.zeros_like(w)
    t = 0
    rate = .005 if method == 'Adam' else .002
    for epoch in range(epochs):
        # Разбиение выборки без повторений
        order = rng.permutation(len(x)) if batch < len(x) else np.arange(len(x))
        for start in range(0, len(x), batch):
            idx = order[start:start+batch]
            point = w-rate*.9*m if method == 'Нестеров' else w
            # Масштабирование суммы
            g = gradient(point, x[idx], y[idx], model, lam*len(idx)/len(x))*len(x)/len(idx)
            t += 1
            if method == 'Нестеров':
                m = .9*m+.1*g
                w -= rate*m
            elif method == 'Adam':
                m = .9*m+.1*g
                v = .999*v+.001*g*g
                w -= rate*(m/(1-.9**t))/(np.sqrt(v/(1-.999**t))+1e-8)
            else:
                w -= rate*g
    return w

def main():
    folder = Path(__file__).parent / 'graphs'
    folder.mkdir(exist_ok=True)
    # Поиск минимума на интервале между центрами экспонент
    z = golden(.35, .65)
    print(f'Задача 1: z = {z:.8f}, f(z) = {f(z):.8f}')
    grid = np.linspace(0, 1, 400)
    plt.plot(grid, f(grid))
    plt.scatter(z, f(z))
    plt.xlabel('z'); plt.ylabel('f(z)'); plt.grid(); plt.savefig(folder/'minimum.png'); plt.close()
    grid = np.linspace(0, 2, 200)
    for lam in [0, .1]:
        for method, batch in [('ГС', 12), ('СГС', 1), ('СГС', 3), ('СГС', 6), ('Нестеров', 3), ('Adam', 3)]:
            print(f'\n{method}, батч {batch}, штраф {lam}')
            plt.scatter(x, y, label='Выборка')
            for model in [1, 2, 3]:
                w = train(model, method, batch, lam)
                print(f'Модель {model}: сумма квадратов = {loss(w,x,y,model):.6f}, сумма квадратов весов = {penalty(w,model):.6f}')
                plt.plot(grid, predict(grid,w,model), label=f'Модель {model}')
            plt.xlabel('x'); plt.ylabel('y'); plt.legend(); plt.grid(); plt.title(f'{method}, батч {batch}, λ = {lam}')
            plt.savefig(folder/f'{method}_{batch}_{lam}.png'); plt.close()

if __name__ == '__main__':
    main()
