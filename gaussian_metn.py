import numpy as np
import matplotlib.pyplot as plt
from typing import Callable


def metropolis(x0: np.ndarray, delta: np.ndarray, 
               dist_func: Callable, steps: int) -> np.ndarray:
    """
    The Metropolis-Hastings algorithm
    """
    shape = tuple([steps] + list(x0.shape))
    vals = np.zeros(shape)
    x_curr = np.copy(x0)
    for i in range(steps):
        vals[i] = x_curr
        x_next = x_curr + delta*(2.0*np.random.rand(*shape[1:]) - 1.0)/2.0
        prob_curr = dist_func(x_curr)
        prob_next = dist_func(x_next)
        if (prob_next >= prob_curr or 
            np.random.rand() <= prob_next/prob_curr):
            x_curr = x_next
    return vals

N_STEPS = 20000

SIGMA = 0.15
gauss1d = lambda x: np.exp(-0.5*x[0]**2/SIGMA**2)
gauss1d2 = lambda x: np.exp(-0.5*x**2/SIGMA**2)
x0 = np.array([0.0])
delta = np.array([2.0])
x_vals = metropolis(x0, delta, gauss1d, N_STEPS)
x_range=[-0.45, 0.55]
hist = plt.hist(x_vals, range=x_range, bins=20)
max_bin = max(hist[0])
x = np.linspace(x_range[0], x_range[1], 100)
plt.plot(x, max_bin*gauss1d2(x), linestyle='--', color='black')
plt.show()
integral = np.sum([gauss1d2(x_i) for x_i in x_vals])/N_STEPS
print(integral)
print(np.sqrt(np.pi/(1.0/(SIGMA**2)))/
      np.sqrt(np.pi/(1.0/(2.0*SIGMA**2))))
plt.close()


SIGMA_X = 0.15
SIGMA_Y = 0.15


def gauss2d(coords):
    x, y = list(coords)
    return np.exp(-0.5*(x**2/SIGMA_X**2 + y**2/SIGMA_Y**2))


x0 = np.array([0.0, 0.0])
delta = np.array([2.0, 2.0])
points = metropolis(x0, delta, gauss2d, N_STEPS)

fig = plt.figure()
ax = fig.add_subplot(1, 1, 1)
ax.scatter(points.T[0], points.T[1], alpha=0.01)
integral = np.sum([gauss2d(points[i]) 
                   for i in range(points.shape[0])])/N_STEPS
print(integral)
print(0.5)
plt.show()
plt.close()