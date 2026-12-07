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

p W is evaluated at r = 2.3, inside the radius of the horizon series: for
damped frequencies both solutions grow outward, and the Wronskian loses
accuracy as exp(2 |Im omega| r) (see scaled_wronskian).

(p W)'(omega_n) is computed as 1 / residue of 1/(p W), by the trapezoidal
rule on a small circle around omega_n. The same samples locate the zero of
p W, so the frequency passed in only has to be within 1e-3 of it, and a
frequency that is not near a zero is rejected (wronskian_zero_and_derivative).

The integral I converges at the horizon only for Im omega_n > -3/4 (the
integrand behaves as (r - 2)^(2 + 4 Im omega)); for higher overtones the data
must vanish near the horizon. Data with compact support, as made by
pyteukolsky.mode_data, give a finite integral at large r.
"""
from functools import lru_cache

import numpy as np
from scipy.integrate import solve_ivp

from .initialdata import window_chebyshev_profile

HORIZON_SERIES_RADIUS = 2.6     # sum the horizon series up to here, integrate beyond
OUTGOING_RAY_LENGTH = 150.0     # shortest complex ray used for R_up (see outgoing_solution)
MATCHING_RADIUS = 2.3           # where the Wronskian is evaluated (see scaled_wronskian)

# Schwarzschild s = -2 QNM frequencies omega_n (M = 1, time dependence
# exp(-i omega t)) for l = 2..8, n = 0..5, from the qnm package, version 0.4.4
# (Stein 2019). They do not depend on m. tests/test_excitation.py checks that
# the scaled Wronskian of this module vanishes at them.
SCHWARZSCHILD_QNM_FREQUENCIES = {
    2: [0.37367168441804177 - 0.08896231568893546j, 0.34671099687916285 - 0.27391487529123504j,
        0.30105345461250427 - 0.47827698322307044j, 0.25150496222643026 - 0.7051482024421033j,
        0.2075145798286828 - 0.9468448909071687j, 0.1692994030698982 - 1.1956080540907499j],
    3: [0.5994432884374902 - 0.09270304794494749j, 0.5826438030333005 - 0.28129811343504457j,
        0.5516849007784522 - 0.47909275096696236j, 0.5119619110583373 - 0.6903370959692395j,
        0.4701740058151432 - 0.9156493925051007j, 0.431386478638837 - 1.1521513621415838j],
    4: [0.8091783775322389 - 0.09416396098892284j, 0.7966315320345002 - 0.28433434940484015j,
        0.7727095326067086 - 0.4799081751211629j, 0.7398367300055386 - 0.6839243190178833j,
        0.7015155092516665 - 0.8982389717591642j, 0.6615724993569992 - 1.1229767535129065j],
    5: [1.0122953121353508 - 0.09487051608160998j, 1.0022210278905581 - 0.2858173817722631j,
        0.9826957608084425 - 0.4803284560140747j, 0.9550040061177076 - 0.6805569086496059j,
        0.9210818438687062 - 0.8881975923884139j, 0.8833357606975248 - 1.1041824639674793j],
    6: [1.2120098206521313 - 0.0952658458420826j, 1.2035739743887541 - 0.2866499251137486j,
        1.187073674602162 - 0.48056449278083396j, 1.1632700618510596 - 0.678590980982517j,
        1.1333241014725928 - 0.8821027711316556j, 1.0987533109658254 - 1.0921150297991853j],
    7: [1.409735120609322 - 0.09550962927604767j, 1.4024709380296785 - 0.2871640654938363j,
        1.3881818455078914 - 0.48070920917072035j, 1.3673559256219812 - 0.6773490653099791j,
        1.3407393954801525 - 0.8781808576850704j, 1.3093280216215475 - 1.0841181013305916j],
    8: [1.6061937282727141 - 0.09567070102686409j, 1.5998113641356102 - 0.28750402020294014j,
        1.5872098762383393 - 0.4808041936470615j, 1.568721040934085 - 0.6765161444181036j,
        1.5448517210956654 - 0.8755246117082113j, 1.516284066538301 - 1.0786121689462476j],
}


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
    if not solution.success:
        raise RuntimeError(f"integration of the radial equation from {r_start} to {r_stop} "
                           f"failed for omega={omega}, l={ell}: {solution.message}")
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
    # the recurrence divides by 2k + P0, which vanishes at omega = -i (k + 3) / 4
    degenerate_index = -P0 / 2
    if abs(degenerate_index.imag) < 1e-12 and abs(degenerate_index.real - round(degenerate_index.real)) < 1e-12 \
            and 0 <= round(degenerate_index.real) < n_terms - 1:
        raise ValueError(f"the horizon series does not exist at omega={omega}: "
                         f"omega = -i (k + 3) / 4 with integer k >= 0")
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
    if r_grid.ndim != 1 or np.any(r_grid <= 2.0) or np.any(np.diff(r_grid) <= 0):
        raise ValueError("r_grid must be one-dimensional, strictly ascending and outside "
                         "the horizon (all r > 2)")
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
        if not solution.success:
            raise RuntimeError(f"integration of R_in to r={far[-1]} failed for omega={omega}, "
                               f"l={ell}: {solution.message}")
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


def outgoing_solution(omega, ell, r, ray_length=None):
    """R_up and dR_up/dr at the real radius r (> 2).

    ray_length: length L of the complex ray on which the asymptotic series is
    evaluated. Default: 150, lengthened to 60/|omega| for small |omega| (the
    series is in powers of 1/(omega r)) and shortened to 600/|omega| for
    large |omega| (exp(i omega h) at the far point is about exp(-|omega| L)
    and must not underflow).

    Not available for omega = 0 or on the negative imaginary axis, where the
    ray would run along the real axis through r = 2 and r = 0. For strongly
    damped frequencies R_up grows as exp(|Im omega| r) and overflows at large r.
    """
    omega = complex(omega)
    if omega == 0 or (abs(omega.real) < 1e-12 * abs(omega) and omega.imag < 0):
        raise ValueError(f"R_up is not available at omega={omega} (zero, or on the negative "
                         f"imaginary axis)")
    if not r > 2.0:
        raise ValueError(f"need r > 2, got {r}")
    if ray_length is None:
        ray_length = min(max(OUTGOING_RAY_LENGTH, 60.0 / abs(omega)), 600.0 / abs(omega))
    angle = np.pi / 2 - np.angle(omega)
    r_far = r + ray_length * np.exp(1j * angle)
    with np.errstate(over="ignore", invalid="ignore"):
        value, slope = _sum_outgoing_series(omega, ell, r_far)
    if not (np.isfinite(value) and np.isfinite(slope)):
        raise OverflowError(f"R_up overflows at r={r} for omega={omega}: it grows as "
                            f"exp(|Im omega| r); use a smaller radius")
    return _integrate_on_line(omega, ell, r_far, complex(r), value, slope)


# ----------------------------------------------------------------------
# Wronskian, overlap integral and excitation coefficient
# ----------------------------------------------------------------------
def weight(omega, r):
    """Delta^2 (r - 2)^(-4 i omega), which puts the radial operator in
    Sturm-Liouville form with p = weight * Delta."""
    delta = r * r - 2 * r
    return delta**2 * np.exp(-4j * omega * np.log(r - 2))


def scaled_wronskian(omega, ell, r_match=MATCHING_RADIUS):
    """p W = p (R_in R_up' - R_in' R_up), evaluated at r_match.

    Analytically p W does not depend on r_match. Numerically it does for
    damped frequencies: both solutions are then dominated by the part that
    grows outward as exp(|Im omega| r), so W is a difference of nearly equal
    terms and loses about exp(2 |Im omega| r_match) in accuracy. The default
    r_match = 2.3 is inside the radius of the horizon series and keeps
    overtones up to n = 6 accurate to 1e-9; r_match of 8 or more gives wrong
    results from n = 4 on.
    """
    inner_value, inner_slope = regular_solution(omega, ell, [r_match])
    outer_value, outer_slope = outgoing_solution(omega, ell, r_match)
    delta = r_match**2 - 2 * r_match
    return (weight(omega, r_match) * delta
            * (inner_value[0] * outer_slope - inner_slope[0] * outer_value))


@lru_cache(maxsize=256)
def wronskian_zero_and_derivative(omega_n, ell, r_match=MATCHING_RADIUS, radius=1e-3, n_points=16):
    """The zero of p W near omega_n and d(p W)/d omega there: (zero, derivative).

    1/(p W) has a simple pole at the zero z0, with residue 1/(p W)'(z0). The
    trapezoidal rule on a circle of the given radius around omega_n gives the
    moments  m_j = mean[z^j / p W(omega_n + z)]:  m_1 is the residue and
    m_2 / m_1 = z0 - omega_n, so the same samples give the derivative and
    locate the zero. With a pole inside, |m_1| is comparable to the radius
    times the mean of |1 / p W| on the circle; with none it is at round-off
    level, which is how a frequency that is not near a zero is recognised.
    If omega_n is more than a quarter of the radius from the zero the circle
    is moved onto the zero, since the error of the rule is
    (distance / radius)^n_points.

    Raises ValueError if no zero of p W lies within `radius` of omega_n, for
    example for a frequency rounded to two decimals. Use find_qnm_frequency
    to get close to a zero first.
    """
    centre = complex(omega_n)
    circle = radius * np.exp(2j * np.pi * np.arange(n_points) / n_points)
    for _ in range(3):
        inverse = 1.0 / np.array([scaled_wronskian(centre + z, ell, r_match) for z in circle])
        residue = np.mean(circle * inverse)
        offset = np.mean(circle**2 * inverse) / residue
        pole_strength = abs(residue) / (radius * np.mean(np.abs(inverse)))
        if not (np.isfinite(offset) and pole_strength > 0.05 and abs(offset) < radius):
            break
        if abs(offset) <= 0.25 * radius:
            return centre + offset, 1.0 / residue
        centre = centre + offset
    raise ValueError(f"no zero of p W within {radius} of omega={omega_n} for l={ell}: "
                     f"the frequency is not a QNM frequency to that accuracy "
                     f"(see find_qnm_frequency)")


def wronskian_derivative(omega_n, ell, r_match=MATCHING_RADIUS, radius=1e-3, n_points=16):
    """d(p W)/d omega at the zero of p W near omega_n (a QNM frequency); see
    wronskian_zero_and_derivative."""
    return wronskian_zero_and_derivative(complex(omega_n), ell, r_match, radius, n_points)[1]


def overlap(omega, ell, r_grid, psi0, dpsi0_dr, v0, check_inner_edge=True):
    """I = int R_in weight source dr, by the trapezoidal rule on r_grid.

    r_grid : real, strictly ascending, all r > 2, and covering the whole
        support of the data: the source must vanish at the first and at the
        last point, otherwise part of the integral is missing and ValueError
        is raised. A uniform grid gives the full accuracy of the trapezoidal
        rule for data that vanish smoothly at both ends.
    check_inner_edge : set to False for data that extend down to the horizon,
        where the source does not vanish at the first point (the integrand
        still does, for Im omega > -3/4, if r_grid starts close to r = 2).
    psi0, v0 : the l-coefficients of the data on r_grid.
    dpsi0_dr : d psi0 / dr on r_grid, or None to use a second-order finite
        difference of psi0 (an analytic derivative is more accurate).
    """
    r_grid = np.asarray(r_grid, dtype=float)
    psi0, v0 = np.asarray(psi0), np.asarray(v0)
    if dpsi0_dr is None:
        dpsi0_dr = np.gradient(psi0, r_grid, edge_order=2)
    dpsi0_dr = np.asarray(dpsi0_dr)
    if not (psi0.shape == v0.shape == dpsi0_dr.shape == r_grid.shape):
        raise ValueError(f"psi0, dpsi0_dr and v0 need the shape of r_grid {r_grid.shape}, got "
                         f"{psi0.shape}, {dpsi0_dr.shape} and {v0.shape}")
    if ell < 2:
        raise ValueError(f"need l >= 2 for spin -2, got {ell}")
    A = r_grid**2 + 2 * r_grid
    B = 4 * r_grid
    C_v = 4 * r_grid + 6
    source = A * v0 - 1j * omega * A * psi0 - B * dpsi0_dr - C_v * psi0
    largest = np.max(np.abs(source))
    if largest > 0 and abs(source[-1]) > 1e-6 * largest:
        raise ValueError("the source does not vanish at the last point of r_grid: the grid "
                         "must cover the support of the data up to its outer edge")
    if check_inner_edge and largest > 0 and abs(source[0]) > 1e-6 * largest:
        raise ValueError("the source does not vanish at the first point of r_grid: the grid "
                         "must cover the support of the data down to its inner edge (for "
                         "data that extend to the horizon pass check_inner_edge=False)")
    regular, _ = regular_solution(omega, ell, r_grid)
    integrand = regular * weight(omega, r_grid) * source
    return np.sum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(r_grid))


def excitation_coefficient(omega_n, ell, r_grid, psi0, dpsi0_dr, v0, r_match=MATCHING_RADIUS,
                           check_inner_edge=True):
    """C_n = i I(omega_n) / (p W)'(omega_n).

    omega_n must be a QNM frequency of this l to within 1e-3; the zero of p W
    near it is located and both I and (p W)' are evaluated there, so a
    frequency known to a few digits gives the same C_n. A frequency farther
    from a zero raises ValueError. See overlap for r_grid, the data and
    check_inner_edge.

    The l-coefficient of the field at a radius r outside the support of the
    data contains C_n R_up(omega_n, r) exp(-i omega_n t) (and, for real data,
    the complex conjugate); the waveform r psi at large r contains
    C_n exp(-i omega_n u), with the retarded time u = t - r - 4 ln(r/2)."""
    zero, derivative = wronskian_zero_and_derivative(complex(omega_n), ell, r_match)
    return 1j * overlap(zero, ell, r_grid, psi0, dpsi0_dr, v0, check_inner_edge) / derivative


# ----------------------------------------------------------------------
# For the data of pyteukolsky.mode_data
# ----------------------------------------------------------------------
def qnm_frequency(ell, n):
    """Schwarzschild s = -2 QNM frequency omega_n of the given l (M = 1): from
    the built-in table for l = 2..8, n = 0..5, otherwise from the qnm package
    (optional dependency: pip install "pyteukolsky[qnm]")."""
    if ell in SCHWARZSCHILD_QNM_FREQUENCIES and 0 <= n < len(SCHWARZSCHILD_QNM_FREQUENCIES[ell]):
        return SCHWARZSCHILD_QNM_FREQUENCIES[ell][n]
    try:
        import qnm
    except ImportError:
        raise ValueError(f"no built-in QNM frequency for l={ell}, n={n} (the table has "
                         f"l = 2..8, n = 0..5); install the qnm package, or pass the "
                         f"frequencies yourself") from None
    # the Schwarzschild frequencies do not depend on m; m = min(l, 2) always exists
    return complex(qnm.modes_cache(s=-2, l=ell, m=min(ell, 2), n=n)(a=0.0)[0])


def find_qnm_frequency(ell, guess, tolerance=1e-12, max_iterations=40):
    """The zero of the scaled Wronskian p W nearest `guess`, by the secant
    method: a QNM frequency computed by this module alone. For n <= 2 it
    agrees with the qnm package to 1e-11 or better from a guess 1% off; for
    higher overtones p W is less accurate and the tolerance may need raising.
    """
    previous, current = complex(guess), complex(guess) * (1 + 1e-4)
    value_previous, value_current = scaled_wronskian(previous, ell), scaled_wronskian(current, ell)
    for _ in range(max_iterations):
        step = value_current * (current - previous) / (value_current - value_previous)
        previous, value_previous = current, value_current
        current = current - step
        if abs(step) < tolerance * abs(current):
            return current
        value_current = scaled_wronskian(current, ell)
    raise RuntimeError(f"no zero of p W found near {guess} for l={ell} "
                       f"to relative tolerance {tolerance}")


def mode_data_excitation(ells, psi_coefficients, v_coefficients, r_inner, r_outer,
                         n_overtones=3, frequencies=None, n_points=4001):
    """Excitation coefficients of the initial data made by
    mode_data(grid, ells, m, psi_coefficients, v_coefficients, r_inner, r_outer):
    the same arguments without the grid and m (at a = 0 neither enters).

    Parameters
    ----------
    ells, psi_coefficients, v_coefficients, r_inner, r_outer : as in mode_data;
        the coefficient arrays have shape (len(ells), n_radial), real or complex.
        With the dictionary c returned by random_mode_data:
        mode_data_excitation(c["ells"], c["psi"], c["v"], c["r_inner"], c["r_outer"]).
    n_overtones : number of modes n = 0 .. n_overtones - 1 for each l (default 3).
    frequencies : optional array (len(ells), n_overtones) of QNM frequencies;
        default: the built-in table (qnm_frequency).
    n_points : points of the radial grid on the support for the overlap integral.

    Returns
    -------
    dict with
      "ells"                   the l values,
      "frequencies"            omega_n, shape (len(ells), n_overtones),
      "coefficients"           C_n of the mode exp(-i omega_n t), same shape,
      "mirror_coefficients"    the coefficient of the mirror mode
                               exp(+i conj(omega_n) t); conj(C_n) for real data.

    The l-coefficient of psi at a radius r outside the support then contains
        sum_n [ C_n R_up(omega_n, r) exp(-i omega_n t)
                + C_n^mirror conj(R_up(omega_n, r)) exp(+i conj(omega_n) t) ]
    (see ringdown_signal).
    """
    psi_coefficients = np.atleast_2d(psi_coefficients)
    v_coefficients = np.atleast_2d(v_coefficients)
    if psi_coefficients.shape[0] != len(ells) or v_coefficients.shape[0] != len(ells):
        raise ValueError("coefficient arrays need one row per l in ells")
    if not 2.0 < r_inner < r_outer:
        raise ValueError(f"need 2 < r_inner < r_outer (M = 1), got {r_inner} and {r_outer}")
    if frequencies is None:
        frequencies = [[qnm_frequency(ell, n) for n in range(n_overtones)] for ell in ells]
    frequencies = np.array(frequencies, dtype=complex)
    if frequencies.shape != (len(ells), n_overtones):
        raise ValueError(f"frequencies must have shape ({len(ells)}, {n_overtones}), "
                         f"got {frequencies.shape}")

    r_grid = np.linspace(r_inner, r_outer, n_points)
    coefficients = np.empty(frequencies.shape, dtype=complex)
    mirror_coefficients = np.empty(frequencies.shape, dtype=complex)
    for row, ell in enumerate(ells):
        psi0, dpsi0_dr = window_chebyshev_profile(psi_coefficients[row], r_grid, r_inner, r_outer)
        v0, _ = window_chebyshev_profile(v_coefficients[row], r_grid, r_inner, r_outer)
        data_is_real = np.isrealobj(psi0) and np.isrealobj(v0)
        for n, omega_n in enumerate(frequencies[row]):
            omega_n = complex(omega_n)
            coefficients[row, n] = excitation_coefficient(omega_n, ell, r_grid, psi0, dpsi0_dr, v0)
            if data_is_real:
                mirror_coefficients[row, n] = np.conj(coefficients[row, n])
            else:
                # the equation has real coefficients: the mirror coefficient of
                # the data is the conjugate of C_n of the conjugated data
                mirror_coefficients[row, n] = np.conj(excitation_coefficient(
                    omega_n, ell, r_grid, np.conj(psi0), np.conj(dpsi0_dr), np.conj(v0)))
    return dict(ells=tuple(ells), frequencies=frequencies, coefficients=coefficients,
                mirror_coefficients=mirror_coefficients)


def ringdown_signal(times, ell, frequencies, coefficients, mirror_coefficients, radius=None,
                    r_outer=None):
    """The QNM part of the l-coefficient of psi predicted by the excitation
    coefficients of one l (one row of the arrays returned by
    mode_data_excitation).

    radius given: psi_l(t, radius),
        sum_n [C_n R_up(omega_n, radius) exp(-i omega_n t) + mirror term].
        This holds only outside the support of the data, radius > r_outer;
        inside the support the sum is not the field. The function does not
        know the support: pass r_outer (the outer edge of the data) to have
        a radius inside it rejected.
    radius None: the waveform r psi_l at large r as a function of the retarded
        time u = t - r - 4 ln(r/2) (M = 1; pass u as `times`),
        sum_n [C_n exp(-i omega_n u) + mirror term]. This definition of u
        fixes the phase of C_n.

    The prompt response and the late-time tail are not part of this sum; it
    describes the signal once the whole of the data has scattered.
    """
    if radius is not None and r_outer is not None and radius <= r_outer:
        raise ValueError(f"radius = {radius} is inside the support of the data "
                         f"(r_outer = {r_outer}); the sum over modes holds only outside it")
    times = np.asarray(times, dtype=float)
    signal = np.zeros(times.shape, dtype=complex)
    for omega_n, c_n, c_mirror in zip(frequencies, coefficients, mirror_coefficients):
        omega_n = complex(omega_n)
        radial = 1.0 if radius is None else outgoing_solution(omega_n, ell, radius)[0]
        signal += c_n * radial * np.exp(-1j * omega_n * times)
        signal += c_mirror * np.conj(radial) * np.exp(1j * np.conj(omega_n) * times)
    return signal
