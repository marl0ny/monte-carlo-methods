from typing import Callable, Tuple
import numpy as np
import matplotlib.pyplot as plt
import scipy.sparse as sparse
from scipy.sparse.linalg import eigsh
from scipy.special import gamma, hermite


def metropolis(x0: np.ndarray, delta: np.ndarray, 
               dist_func: Callable, steps: int) -> np.ndarray:
    """
    The Metropolis-Hastings algorithm
    """
    shape: Tuple[int] = tuple([steps] + list(x0.shape))
    vals: np.ndarray = np.zeros(shape)
    x_curr = np.copy(x0)
    for i in range(steps):
        vals[i] = x_curr
        x_next = x_curr + delta*(2.0*np.random.rand(*shape[1::]) - 1.0)/2.0
        prob_curr = dist_func(x_curr)
        prob_next = dist_func(x_next)
        if (prob_next >= prob_curr or 
            np.random.rand() <= prob_next/prob_curr):
            x_curr = x_next
    return vals


def sho_eigenstate(n, x, m=1.0, omega=1.0, hbar=1.0):
    """
    The analytical eigenstates and energy eigenvalues
    for the 1D harmonic oscillator can be found here:
    https://en.wikipedia.org/wiki/Quantum_harmonic_oscillator
    #One-dimensional_harmonic_oscillator
    """
    return (1.0/np.sqrt(2**n*gamma(n+1))*
            (m*omega/(np.pi*hbar))**0.25*
            np.exp(-m*omega*x**2/(2.0*hbar))*
            hermite(n)(np.sqrt(m*omega/hbar)*x)
           )


def harmonic_oscillator_potential(x, omega=1.0, m=1.0):
    return m*omega**2*x**2/2.0


def action_integral(path: np.ndarray, potential, **kw) -> float:
    """
    Integrate the discrete Euclidean action

    Axis 0 is assumed to index each spatial coordinate while axis 1
    indexes each time slice.
    """
    path0 = (np.roll(path, 1) if len(path.shape) <= 1 
             else np.roll(path, 1, axis=1))
    potential = potential((path0 + path)/2.0, **kw)
    exp_paths = np.exp(-M*(path - path0)**2/(2.0*DT) - DT*potential)
    return np.product(exp_paths)
    # sum_paths = np.sum(M*(path - path0)**2/(2.0*DT) + DT*potential)
    # return sum_paths


N = 200
STEPS = 2000
DT = 1.0
M = 1.0
OMEGA = 1.0


def harmonic_oscillator_sim():
    D = 2
    # Not subtracting by 0.5 would centre things at 0.5
    path_start = np.random.rand(D, N) - 0.5
    delta = 0.25*np.ones([D, N])
    def ho_action_integral(path):
        return action_integral(path, harmonic_oscillator_potential,
                               m=M, omega=OMEGA)
    lines = metropolis(path_start, delta, ho_action_integral, STEPS)
    lines = lines[STEPS//5:]
    print(lines.shape)
    fig = plt.figure()
    ax = fig.add_subplot(1, 2, 1, aspect='equal', xlabel='x', ylabel='y', 
                         facecolor='black')
    for i in range(0, 4*STEPS//5, 50):
        ax.scatter(lines[i, 0], lines[i, 1], alpha=0.025, color='white')
    ax.grid(linestyle='--')
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    x, y = np.meshgrid(np.linspace(xlim[0], xlim[1], 400), 
                       np.linspace(ylim[1], ylim[0], 400))
    analytic_eigenstate = 1000.0*sho_eigenstate(0, x)*sho_eigenstate(0, y)
    ax2 = fig.add_subplot(1, 2, 2, aspect='equal', xlabel='x', ylabel='y')
    ax2.imshow(analytic_eigenstate**2, extent = xlim + ylim, 
               interpolation='bilinear')
    ax2.grid()
    # print(xlim, ylim)
    plt.show()
    plt.close()


harmonic_oscillator_sim()


# t = np.linspace(0, 2.0*np.pi - 2.0*np.pi/100, 100)
# dt = t[1] - t[0]
# x = np.cos(t)
# y = np.sin(t)
# r = np.array([x, y]).T
# plt.plot(r.T[0], r.T[1])
# v = (r - np.roll(r, 1, axis=0))/dt
# plt.plot(v.T[0], v.T[1])
# plt.show()
# plt.close()
