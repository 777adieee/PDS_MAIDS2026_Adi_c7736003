# Task 1
import numpy as np

a = np.array([2, 3, 4])
print(a)
print(a.dtype)
b = np.array([1.2, 3.5, 5.1])
print(b.dtype)

# Task 2
c = np.array([[1, 2], [3, 4]], dtype=complex)
print(c)

# Task 3
zeros = np.zeros((3, 4))
ones = np.ones((2, 3), dtype=np.int16)
empty = np.empty((2, 3))
print(zeros)
print(ones)
print(empty)

# Task 4
print(np.arange(10, 30, 5))
print(np.linspace(0, 2, 9))

from numpy import pi
x = np.linspace(0, 2 * pi, 100)
y = np.sin(x)
print(y[:5])

# Task 5
a = np.array([20, 30, 40, 50])
b = np.arange(4)
print(a - b)
print(b ** 2)
print(10 * np.sin(a))

# Task 6
A = np.array([[1, 1], [0, 1]])
B = np.array([[2, 0], [3, 4]])
print(A * B)
print(A @ B)

# Task 7
b = np.arange(12).reshape(3, 4)
print(b)
print(b.sum(axis=0))
print(b.min(axis=1))
print(b.cumsum(axis=1))

# Task 8
a = np.arange(10) ** 3
print(a[2])
print(a[2:5])
print(a[:6:2])
print(a[::-1])
print(a[a > 100])

# Task 9
def f(x, y):
    return 10 * x + y


b = np.fromfunction(f, (5, 4), dtype=int)
print(b[:, 1])
print(b[1:3, :])

# Task 10
a = np.floor(10 * np.random.random((3, 4)))
print(a.shape)
print(a.ravel())
print(a.reshape(6, 2))
print(a.T)

# Task 11
print(np.vstack((a, a)))
print(np.hstack((a, a)))
print(np.hsplit(a, 2))

# Mini Case Study
sensor = np.array([
    [21.5, 22.1, 21.9],
    [20.9, 21.3, 21.0],
    [22.4, 22.8, 23.0]
])

print(sensor.mean(axis=1))
print(sensor.max())
normalised = (sensor - sensor.min()) / (sensor.max() - sensor.min())
print(normalised)
print(sensor[sensor > sensor.mean()])

# Challenge
data = np.random.randint(0, 100, size=(10, 5))
col_means = data.mean(axis=0)
centered = data - col_means
above_one_std = centered[centered > data.std(axis=0)]

print(col_means)
print(centered)
print(above_one_std)
