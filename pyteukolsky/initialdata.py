"""
Initial-data helpers for the Teukolsky solver.
"""

import numpy as np
from math import lgamma


def jacobi_polynomial_table(max_degree, alpha, beta, x):
    """Jacobi polynomials P_n^(alpha, beta)(x) for n = 0 .. max_degree, by the
    three-term recurrence, in one pass; shape (max_degree + 1,) + x.shape.

    The recurrence is stable for x in [-1, 1] at any degree, unlike the
    explicit alternating sums, which lose all accuracy for large degree.
    """
    x = np.asarray(x, dtype=float)
    table = np.empty((max_degree + 1,) + x.shape)
    table[0] = 1.0
    if max_degree == 0:
        return table
    table[1] = 0.5 * (alpha - beta + (alpha + beta + 2.0) * x)
    for n in range(2, max_degree + 1):
        # standard recurrence (Abramowitz & Stegun 22.7.1), with c = 2n + alpha + beta
        c = 2.0 * n + alpha + beta
        lead = 2.0 * n * (n + alpha + beta) * (c - 2.0)
        shift = (c - 1.0) * (alpha**2 - beta**2)
        slope = (c - 2.0) * (c - 1.0) * c
        back = 2.0 * (n + alpha - 1.0) * (n + beta - 1.0) * c
        table[n] = ((shift + slope * x) * table[n - 1] - back * table[n - 2]) / lead
    return table


def jacobi_polynomial(degree, alpha, beta, x):
    """Jacobi polynomial P_degree^(alpha, beta)(x) (see jacobi_polynomial_table)."""
    return jacobi_polynomial_table(degree, alpha, beta, x)[degree]


def _log_binomial(n, k):
    return lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1)


def swsh(spin, ell, m, mu):
    """Spin-weighted spherical harmonic _{spin}Y_{ell,m}(mu) at phi=0.

        _{s}Y_{lm}(theta) = sqrt((2l+1)/4pi) d^l_{m',m}(theta),   m' = -s,

    with the Wigner d-function written through a Jacobi polynomial
    (e.g. Wikipedia, "Wigner D-matrix"):

        d^l_{m'm} = (-1)^lam sqrt[C(2l-k, k+a) / C(k+b, b)]
                    sin(theta/2)^a cos(theta/2)^b P_k^(a,b)(cos theta),

    k = min(l+m, l-m, l+m', l-m'), a = |m - m'|, b = 2l - 2k - a and
    lam = m' - m when k = l+m or k = l-m', otherwise 0.  The polynomial is
    evaluated by its recurrence, so the result is accurate to round-off for
    every ell. The explicit alternating sum of factorials used before lost
    accuracy at high l: for m = 2 the error in the normalisation was 1e-10
    at l = 30 and 1e-2 at l = 54, and the factorials overflowed at l = 58.
    The sign
    convention is the same as that sum's (tests/test_spectral_grid.py
    compares the two).

    Parameters
    ----------
    spin : int  (must be -2; only s=-2 gravitational SWSHs are implemented)
    ell  : int  (>= |spin|)
    m    : int  (-ell <= m <= ell)
    mu   : array_like  mu = cos(theta) in [-1, 1]

    Returns
    -------
    ndarray, real, same shape as mu.
    """
    mu = np.asarray(mu, dtype=float)
    if spin != -2:
        raise NotImplementedError("Only spin=-2 implemented")
    if ell < abs(spin):
        raise ValueError(f"ell={ell} must be >= |spin|={abs(spin)}")
    if abs(m) > ell:
        raise ValueError(f"|m|={abs(m)} > ell={ell}")

    m_prime = -spin
    candidates = {"l+m": ell + m, "l-m": ell - m,
                  "l+m'": ell + m_prime, "l-m'": ell - m_prime}
    which = min(candidates, key=candidates.get)
    degree = candidates[which]
    a = abs(m - m_prime)
    b = 2 * ell - 2 * degree - a
    sign_exponent = (m_prime - m) if which in ("l+m", "l-m'") else 0
    sign = -1.0 if sign_exponent % 2 else 1.0

    half_sin = np.sqrt(np.maximum((1.0 - mu) / 2.0, 0.0))   # sin(theta/2)
    half_cos = np.sqrt(np.maximum((1.0 + mu) / 2.0, 0.0))   # cos(theta/2)
    log_scale = 0.5 * (_log_binomial(2 * ell - degree, degree + a)
                       - _log_binomial(degree + b, b))
    # The square-root prefactor and the powers of sin and cos(theta/2) are
    # multiplied as logarithms: at high l (e.g. l = m = 1100) the prefactor
    # alone overflows a float, while the product is of order 1. At a pole
    # log(0) = -inf, so the product is exp(-inf) = 0 when the power is
    # positive; a zero power is left out and contributes a factor 1.
    with np.errstate(divide="ignore"):
        log_envelope = log_scale
        if a > 0:
            log_envelope = log_envelope + a * np.log(half_sin)
        if b > 0:
            log_envelope = log_envelope + b * np.log(half_cos)
    wigner_d = sign * np.exp(log_envelope) * jacobi_polynomial(degree, a, b, mu)
    return np.sqrt((2 * ell + 1) / (4.0 * np.pi)) * wigner_d


def gaussian_pulse(grid, r0, sigma_r, ell=2, m=2, spin=-2,
                   sigma_mu=None, amplitude=1.0):
    """Gaussian pulse in r times SWSH angular profile.

    Returns
        psi = amplitude * exp(-((R - r0)/sigma_r)^2) * swsh(spin, ell, m, MU)

    For a time-symmetric start pass psi as both psi0 and psi1 to
    Evolution.set_initial_data (v = 0 exactly).

    Parameters
    ----------
    grid     : Grid
    r0       : float, pulse center radius
    sigma_r  : float, pulse width in r
    ell, m   : int (default 2, 2)
    spin     : int (default -2)
    sigma_mu : float or None
        If given, multiply by exp(-(MU/sigma_mu)^2) to suppress the field
        near the poles (useful when the potential has a near-pole singularity).
    amplitude : float (default 1.0)

    Returns
    -------
    complex128 array of shape grid.shape
    """
    R  = grid.R
    MU = grid.MU

    f_r   = np.exp(-((R - r0) / sigma_r)**2)
    f_ang = swsh(spin, ell, m, MU)

    psi = amplitude * f_r * f_ang
    if sigma_mu is not None:
        psi = psi * np.exp(-(MU / sigma_mu)**2)

    return psi.astype(complex)
