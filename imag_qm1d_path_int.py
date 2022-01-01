"""
This article was helpful:

Marise J. E. Westbroek, Peter R. King, 
Dimitri D. Vvedensky, Stephan Durr,
"User's guide to Monte Carlo methods for evaluating path integrals",
American Journal of Physics, Vol. 86, Issue 4 (2018)
https://doi.org/10.1119/1.5024926
(https://arxiv.org/abs/1712.08508v2[physics.comp-ph])

"""
from typing import Callable, Tuple
import numpy as np
import matplotlib.pyplot as plt
import scipy.sparse as sparse
from scipy.sparse.linalg import eigsh
from scipy.special import gamma, hermite


def metropolis(x0: np.ndarray, delta: np.array, 
               dist_func: Callable, steps: int) -> np.ndarray:
    """
    The Metropolis-Hastings algorithm
    """
    vals = np.zeros([steps, len(x0)])
    x_curr = np.copy(x0)
    for i in range(steps):
        np.copyto(vals[i], x_curr)
        x_next = x_curr + delta*np.array([(2.0*np.random.rand() - 1.0)*0.5
                                            for __ in range(len(x0))])
        prob_curr = dist_func(x_curr)
        prob_next = dist_func(x_next)
        if (prob_next >= prob_curr or 
            np.random.rand() <= prob_next/prob_curr):
            x_curr = x_next
    return vals


def harmonic_oscillator_potential(x, omega=1.0, m=1.0):
    return m*omega**2*x**2/2.0


def double_well_potential(x, a=4.0, spacing=2.0):
    return a*(x**2 - (spacing/2.0)**2)**2


def action_integral(path: np.ndarray, 
                    potential: Callable, dt: float, **kw) -> float:
    """
    Integrate the discrete Euclidean action
    """
    path0 = np.roll(path, 1)
    potential = potential((path0 + path)/2.0, **kw)
    exp_paths = np.exp(-M*(path - path0)**2/(2.0*dt) - dt*potential)
    return np.product(exp_paths)
    # sum_paths = np.sum(M*(path - path0)**2/(2.0*dt) + dt*potential)
    # return sum_paths


def discrete_hamiltonian_eigenstates(x: np.ndarray, potential: Callable, 
                                     hbar=1.0, m=1.0, n_states=10
                                    ) -> Tuple[np.ndarray, np.ndarray]:
    dx = x[1] - x[0]
    n = len(x)
    diag = -hbar**2/(2*m*dx**2)*np.ones([n])
    diags = np.array([diag, -2.0*diag, diag])
    T = sparse.spdiags(diags, np.array([1.0, 0.0, -1.0]), n, n)
    U = sparse.diags(potential(x), (0))
    H = T + U
    return eigsh(H, which='LM', k=n_states, sigma=0.0)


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


N = 200
STEPS = 20000
DT = 1.0
M = 1.0
OMEGA = 1.0


def double_well_sim(number_of_timesteps, dt):
    n = number_of_timesteps
    delta = 0.25*np.ones([n])
    path_start = np.array([1.8/2.0 if np.random.rand() > 0.5 else -1.8/2.0
                           for _ in range(n)])
    def double_well_action_integral(path):
        return action_integral(path, double_well_potential, dt,
                               a=4.0, spacing=1.8)
    lines = metropolis(path_start, delta, double_well_action_integral, STEPS)
    lines = lines[STEPS//5:]
    for i in range(0, 4*STEPS//5, 100):
        plt.plot(lines[i], color='black', alpha=0.25, linewidth=0.5)
    plt.title('Paths')
    plt.xlabel('Time')
    plt.ylabel('x')
    plt.show()
    plt.close()
    lines_flat = lines.flatten()
    x_range=[min(lines_flat), max(lines_flat)]
    # x_range=[-0.35, 0.45]
    n_bins = 41
    x = np.linspace(x_range[0], x_range[1], n_bins)
    x2 = np.linspace(x_range[0], x_range[1], 512)
    hist = plt.hist(lines_flat, 
                    range=x_range, bins=n_bins, 
                    label='Using Monte Carlo Path Integral Method')
    max_bin = max(hist[0])
    e = discrete_hamiltonian_eigenstates(x2, double_well_potential, 
                                         n_states=2)
    prob = e[1].T[0]**2
    prob = prob/np.sum(prob)
    plt.plot(x2, len(lines_flat)*((x[1] - x[0])/(x2[1] - x2[0]))*prob, 
            label='Using Diagonalization of Discrete Hamiltonian')
    ylim = plt.ylim()
    plt.plot(x2, 0.5*max_bin*double_well_potential(x2)/
                (double_well_potential(x2)[len(x2)//2]),
             linestyle='--', color='grey', alpha=0.5)
    plt.ylim(ylim)
    plt.title('Numerical Double Well Ground State \nProbability Distribution')
    plt.legend()
    plt.xlabel('x')
    plt.show()
    plt.close()


def harmonic_oscillator_sim(number_of_timesteps, dt):
    n = number_of_timesteps
    path_start = 2.0*np.array([0.5*(2.0*np.random.rand() - 1.0)
                               for _ in range(number_of_timesteps)])
    delta = 0.25*np.ones([n])
    def ho_action_integral(path):
        return action_integral(path, harmonic_oscillator_potential,
                               dt, m=M, omega=OMEGA)
    lines = metropolis(path_start, delta, ho_action_integral, STEPS)
    lines = lines[STEPS//5:]
    for i in range(0, 4*STEPS//5, 100):
        plt.plot(lines[i], color='black', alpha=0.25, linewidth=0.5)
    plt.title('Paths')
    plt.xlabel('Time')
    plt.ylabel('x')
    plt.show()
    plt.close()
    lines_flat = lines.flatten()
    # <x2> expectation value
    exp_x2 = np.sum((lines_flat**2/len(lines_flat)))
    print(exp_x2)
    x_range=[min(lines_flat), max(lines_flat)]
    plt.hist(lines_flat, 
             range=x_range, bins=51, 
             label='Numerical Probability Distribution')
    x = np.linspace(x_range[0], x_range[1], 51)
    analytic_prob = sho_eigenstate(0, x, m=M, 
                                omega=OMEGA, hbar=1.0)**2
    analytic_prob = analytic_prob/(np.sum(analytic_prob))
    plt.plot(x, len(lines_flat)*analytic_prob, 
            label='Analytic Solution')
    plt.title('Harmonic Oscillator Ground State')
    plt.xlabel('x')
    plt.show()
    plt.close()


steps_dt = {100: 2.0, 200: 1.0, 400: 0.5}
for n in steps_dt.keys():
    double_well_sim(n, steps_dt[n])
    harmonic_oscillator_sim(n, steps_dt[n])
# double_well_sim()