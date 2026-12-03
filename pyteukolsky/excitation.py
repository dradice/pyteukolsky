"""Quasinormal-mode excitation coefficients of initial data, from the radial
Green's function (a = 0, s = -2, one l; pyteukolsky's variables, M = 1).

The derivation is in docs/qnm_excitation.tex; this docstring summarises it.

Equations
---------
pyteukolsky evolves, for one l at a = 0,
    A psi_tt - B psi_tr - C_v psi_t - Delta psi_rr - C_r psi_r + lam psi = 0,
with A = r^2 + 2r, B = 4r, C_v = 4r + 6, C_r = 6r - 6, Delta = r^2 - 2r and
lam = (l - 2)(l + 3), t the ingoing Kerr-Schild time. The Laplace transform
psi_hat(omega, r) = int_0^inf exp(i omega t) psi dt satisfies
    Delta psi_hat'' + (C_r - i omega B) psi_hat' + (A omega^2 - i omega C_v - lam) psi_hat
        = -source(r),
    source = A v0 - i omega A psi0 - B psi0' - C_v psi0,
where psi0 and v0 = d_t psi are the initial data. With
    weight(r) = Delta^2 (r - 2)^(-4 i omega)   and   p = weight * Delta
the left-hand side times weight is (p psi_hat')' + weight (A omega^2 - ...) psi_hat.

Two solutions of the homogeneous equation are used:
  R_in   regular at the horizon: R_in = sum_k a_k (r - 2)^k with a_0 = 1;
  R_up   outgoing: R_up = exp(i omega h) Phi(2/r) / r, h = r + 4 ln(r/2),
         with Phi(0) = 1.
p W = p (R_in R_up' - R_in' R_up) does not depend on r and vanishes at the QNM
frequencies omega_n. Outside the support of the data
    psi_hat(omega, r) = -R_up(r) I(omega) / (p W),  I(omega) = int R_in weight source dr.
Closing the inverse transform around the poles omega_n, the field at a radius r
outside the support contains
    C_n R_up(omega_n, r) exp(-i omega_n t),   C_n = i I(omega_n) / (p W)'(omega_n),
and, since r exp(-i omega h) R_up tends to 1, the waveform r psi at large r
contains C_n exp(-i omega_n u) with u = t - h. For real initial data each
mode comes with its mirror at -conj(omega_n), so the real field contains
2 Re[C_n R_up exp(-i omega_n t)].

Numerical method
----------------
R_in: the series about r = 2 (radius of convergence 2, the distance to r = 0)
is summed up to r = 2.6; beyond, the ODE is integrated outward (DOP853). At a
QNM frequency the outgoing part of R_in grows outward, so this direction is
stable.

R_up: the asymptotic series of Phi in sigma = 2/r, truncated at its smallest
term, gives the value at a far point r_match + L exp(i angle) on a ray in the
complex r plane; the ODE is integrated inward along the ray to r_match. With
angle = pi/2 - arg(omega), exp(i omega r) decreases outward along the ray, so
the inward integration follows the growing solution and is stable also for
Im omega < 0.

(p W)'(omega_n) is computed as 1 / residue of 1/(p W) at omega_n, by the
trapezoidal rule on a small circle around omega_n.

The integral I converges at the horizon only for Im omega_n > -3/4 (the
integrand behaves as (r - 2)^(2 + 4 Im omega)); for higher overtones the data
must vanish near the horizon. Data with compact support, as made by
pyteukolsky.mode_data, give a finite integral at large r.
"""
import numpy as np
from scipy.integrate import solve_ivp

HORIZON_SERIES_RADIUS = 2.6     # sum the horizon series up to here, integrate beyond
OUTGOING_RAY_LENGTH = 150.0     # length of the complex ray used for R_up


def _ode_coefficients(r, omega, ell):
    """Delta, and the coefficients of psi' and psi in the homogeneous equation."""
    lam = (ell - 2) * (ell + 3)
    delta = r * r - 2 * r
    first = (6 * r - 6) - 4j * omega * r
    zeroth = (r * r + 2 * r) * omega**2 - 1j * omega * (4 * r + 6) - lam
    return delta, first, zeroth


def _integrate_on_line(omega, ell, r_start, r_stop, value, slope):
    """Integrate the homogeneous equation along the straight line from r_start
    to r_stop in the complex r plane; returns (value, slope) at r_stop."""
    direction = r_stop - r_start

    def rhs(s, y):
        r = r_start + s * direction
        delta, first, zeroth = _ode_coefficients(r, omega, ell)
        return [y[1] * direction, -(first * y[1] + zeroth * y[0]) / delta * direction]

    solution = solve_ivp(rhs, (0.0, 1.0), [complex(value), complex(slope)],
                         method="DOP853", rtol=1e-12, atol=0.0)
    return solution.y[0, -1], solution.y[1, -1]


# ----------------------------------------------------------------------
# R_in: regular at the horizon
# ----------------------------------------------------------------------
def horizon_series(omega, ell, n_terms=200):
    """Coefficients a_k of R_in = sum_k a_k (r - 2)^k, a_0 = 1.

    With x = r - 2: Delta = 2x + x^2, the psi' coefficient is P0 + P1 x and the
    psi coefficient is Q0 + Q1 x + Q2 x^2, which gives the recurrence below.
    """
    lam = (ell - 2) * (ell + 3)
    P0, P1 = 6 - 8j * omega, 6 - 4j * omega
    Q0 = 8 * omega**2 - 14j * omega - lam
    Q1 = 6 * omega**2 - 4j * omega
    Q2 = omega**2
    a = np.zeros(n_terms, dtype=complex)
    a[0] = 1.0
    for k in range(n_terms - 1):
        total = (k * (k - 1) + P1 * k + Q0) * a[k]
        if k >= 1:
            total += Q1 * a[k - 1]
        if k >= 2:
            total += Q2 * a[k - 2]
        a[k + 1] = -total / ((k + 1) * (2 * k + P0))
    return a


def _sum_horizon_series(a, r):
    """R_in and dR_in/dr at r from the series coefficients a."""
    powers = np.arange(len(a))
    x = r - 2
    return np.sum(a * x**powers), np.sum(a[1:] * powers[1:] * x ** (powers[1:] - 1))


def regular_solution(omega, ell, r_grid, r_series=HORIZON_SERIES_RADIUS):
    """R_in and dR_in/dr on r_grid (real, ascending, all > 2)."""
    r_grid = np.asarray(r_grid, dtype=float)
    a = horizon_series(omega, ell)
    values = np.zeros(len(r_grid), dtype=complex)
    slopes = np.zeros(len(r_grid), dtype=complex)
    near = r_grid <= r_series
    for i in np.flatnonzero(near):
        values[i], slopes[i] = _sum_horizon_series(a, r_grid[i])
    far = r_grid[~near]
    if len(far):
        start_value, start_slope = _sum_horizon_series(a, r_series)

        def rhs(r, y):
            delta, first, zeroth = _ode_coefficients(r, omega, ell)
            return [y[1], -(first * y[1] + zeroth * y[0]) / delta]

        solution = solve_ivp(rhs, (r_series, far[-1]), [start_value, start_slope], t_eval=far,
                             method="DOP853", rtol=1e-12, atol=0.0)
        values[~near], slopes[~near] = solution.y[0], solution.y[1]
    return values, slopes


# ----------------------------------------------------------------------
# R_up: outgoing
# ----------------------------------------------------------------------
def outgoing_series(omega, ell, n_terms=40):
    """Coefficients e_k of Phi = sum_k e_k sigma^k (sigma = 2/r, e_0 = 1), where
    R_up = exp(i omega h) Phi / r. The series is asymptotic, not convergent."""
    lam = (ell - 2) * (ell + 3)
    e = np.zeros(n_terms, dtype=complex)
    e[0] = 1.0
    for k in range(n_terms - 1):
        previous = e[k - 1] if k >= 1 else 0.0
        total = (((k - 1) * (k - 2) * previous - k * (k - 1) * e[k]) / 2
                 + ((k - 1) * previous + 2 * k * e[k]) / 2
                 + ((lam + 4) * e[k] - previous) / 2
                 - 8 * omega**2 * (e[k] + previous)
                 - 4j * omega * (k - 1) * previous
                 - 4j * omega * e[k])
        e[k + 1] = -total / (2j * omega * (k + 1))
    return e


def _sum_outgoing_series(omega, ell, r):
    """R_up and dR_up/dr at a (complex) r far out, with the series stopped at
    its smallest term."""
    e = outgoing_series(omega, ell)
    sigma = 2.0 / r
    terms = e * sigma ** np.arange(len(e))
    n_keep = int(np.argmin(np.abs(terms[1:]))) + 1
    powers = np.arange(n_keep)
    phi = np.sum(e[:n_keep] * sigma**powers)
    dphi_dsigma = np.sum(e[1:n_keep] * powers[1:] * sigma ** (powers[1:] - 1))
    height = r + 4 * np.log(r / 2)
    dheight_dr = 1 + 4 / r
    phase = np.exp(1j * omega * height)
    value = phase * phi / r
    slope = phase * (1j * omega * dheight_dr * phi / r - phi / r**2 - 2 * dphi_dsigma / r**3)
    return value, slope


def outgoing_solution(omega, ell, r, ray_length=OUTGOING_RAY_LENGTH):
    """R_up and dR_up/dr at the real radius r (> 2)."""
    angle = np.pi / 2 - np.angle(omega)
    r_far = r + ray_length * np.exp(1j * angle)
    value, slope = _sum_outgoing_series(omega, ell, r_far)
    return _integrate_on_line(omega, ell, r_far, complex(r), value, slope)


# ----------------------------------------------------------------------
# Wronskian, overlap integral and excitation coefficient
# ----------------------------------------------------------------------
def weight(omega, r):
    """Delta^2 (r - 2)^(-4 i omega), which puts the radial operator in
    Sturm-Liouville form with p = weight * Delta."""
    delta = r * r - 2 * r
    return delta**2 * np.exp(-4j * omega * np.log(r - 2))


def scaled_wronskian(omega, ell, r_match=4.0):
    """p W = p (R_in R_up' - R_in' R_up), evaluated at r_match (it does not
    depend on r_match)."""
    inner_value, inner_slope = regular_solution(omega, ell, [r_match])
    outer_value, outer_slope = outgoing_solution(omega, ell, r_match)
    delta = r_match**2 - 2 * r_match
    return (weight(omega, r_match) * delta
            * (inner_value[0] * outer_slope - inner_slope[0] * outer_value))


def wronskian_derivative(omega_n, ell, r_match=4.0, radius=1e-3, n_points=16):
    """d(p W)/d omega at a QNM frequency omega_n, as 1 / (residue of 1/(p W)),
    the residue by the trapezoidal rule on a circle of the given radius."""
    circle = radius * np.exp(2j * np.pi * np.arange(n_points) / n_points)
    values = np.array([scaled_wronskian(omega_n + z, ell, r_match) for z in circle])
    return 1.0 / np.mean(circle / values)


def overlap(omega, ell, r_grid, psi0, dpsi0_dr, v0):
    """I = int R_in weight source dr, by the trapezoidal rule on r_grid (real,
    ascending, > 2, covering the support of the data). psi0, dpsi0_dr and v0
    are the l-coefficients of the data on r_grid."""
    r_grid = np.asarray(r_grid, dtype=float)
    A = r_grid**2 + 2 * r_grid
    B = 4 * r_grid
    C_v = 4 * r_grid + 6
    source = A * v0 - 1j * omega * A * psi0 - B * dpsi0_dr - C_v * psi0
    regular, _ = regular_solution(omega, ell, r_grid)
    integrand = regular * weight(omega, r_grid) * source
    return np.sum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(r_grid))


def excitation_coefficient(omega_n, ell, r_grid, psi0, dpsi0_dr, v0, r_match=4.0):
    """C_n = i I(omega_n) / (p W)'(omega_n).

    The l-coefficient of the field at a radius r outside the support of the
    data contains C_n R_up(omega_n, r) exp(-i omega_n t) (and, for real data,
    the complex conjugate); the waveform r psi at large r contains
    C_n exp(-i omega_n u)."""
    return (1j * overlap(omega_n, ell, r_grid, psi0, dpsi0_dr, v0)
            / wronskian_derivative(omega_n, ell, r_match))
