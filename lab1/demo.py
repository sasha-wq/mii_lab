import numpy as np
from jacobi_eigen import eigh

# Исходная симметричная матрица
A = np.array([[4, 2, 1], [2, 3, 5], [1, 5, 2]])
w, V = eigh(A)
print('Исходная матрица:')
print(A)
print('Собственные числа:')
print(w)
print('Собственные векторы (по столбцам):')
print(V)
# Проверка равенства AV = VΛ
print('Норма невязки:', np.linalg.norm(A @ V - V*w))
