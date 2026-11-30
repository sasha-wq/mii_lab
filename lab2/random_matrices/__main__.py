from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from . import spacings, wigner

def main():
    out = Path(__file__).resolve().parents[1] / 'graphs'
    out.mkdir(exist_ok=True)
    rng = np.random.default_rng(42)
    for kind, name in [('normal', 'Нормальный'), ('binary', 'Дискретный')]:
        for n in [2, 4, 16]:
            # Вычисление расстояний для 10000 матриц
            s = spacings(n, 10000, kind, rng)
            fraction = (s < 0.1).mean()
            print(f'{name} ансамбль, размер {n} × {n}')
            print(f'Среднее расстояние: {s.mean():.6f}')
            print(f'Доля расстояний меньше 0.1: {fraction:.4f}')
            # Построение гистограммы и теоретической кривой
            x = np.linspace(0, max(4, s.max()), 500)
            plt.figure()
            plt.hist(s, bins=40, range=(0, x[-1]), density=True, label='Эксперимент', alpha=0.65)
            plt.plot(x, wigner(x), label='Догадка Вигнера')
            plt.xlabel('Нормированное расстояние s')
            plt.ylabel('Плотность')
            plt.title(f'{name} ансамбль, {n} × {n}')
            plt.legend()
            plt.tight_layout()
            plt.savefig(out / f'{kind}_{n}.png', dpi=140)
    print('Графики сохранены в папке graphs')
    plt.show()

if __name__ == '__main__':
    main()
