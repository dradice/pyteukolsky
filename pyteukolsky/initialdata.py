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


# ----------------------------------------------------------------------
# Initial data from angular modes x Chebyshev radial basis
# ----------------------------------------------------------------------
def window_chebyshev_profile(coefficients, r, r_inner, r_outer):
    """Radial profile W(r) * sum_k coefficients[k] T_k(x) and its r-derivative.

    x = 2 (r - r_inner) / (r_outer - r_inner) - 1 maps the support to [-1, 1],
    and W = exp(1 - 1 / (1 - x^2)) is a smooth window (all derivatives vanish
    at x = +-1, W = 1 at the centre). Both are zero outside the support.

    Parameters
    ----------
    coefficients : array_like, shape (n_radial,), real or complex
    r            : ndarray of radii (any shape)
    r_inner, r_outer : float, support of the profile (r_inner < r_outer)

    Returns
    -------
    (profile, d_profile_dr), ndarrays of the shape of r; complex if the
    coefficients are.
    """
    if not r_inner < r_outer:
        raise ValueError(f"need r_inner < r_outer, got {r_inner} and {r_outer}")
    r = np.asarray(r, dtype=float)
    coefficients = np.asarray(coefficients)
    half_width = 0.5 * (r_outer - r_inner)
    x = (r - r_inner) / half_width - 1.0
    inside = np.abs(x) < 1.0
    value_type = np.result_type(coefficients.dtype, float)
    profile = np.zeros(r.shape, dtype=value_type)
    slope = np.zeros(r.shape, dtype=value_type)
    xi = x[inside]
    window = np.exp(1.0 - 1.0 / (1.0 - xi**2))
    window_slope = window * (-2.0 * xi / (1.0 - xi**2) ** 2)          # dW/dx
    series = np.polynomial.chebyshev.chebval(xi, coefficients)
    series_slope = np.polynomial.chebyshev.chebval(
        xi, np.polynomial.chebyshev.chebder(coefficients))           # d(series)/dx
    profile[inside] = window * series
    slope[inside] = (window_slope * series + window * series_slope) / half_width
    return profile, slope


def mode_data(grid, ells, m, psi_coefficients, v_coefficients, r_inner, r_outer, spin=-2):
    """Initial data psi(r, mu) and v = d_t psi as sums over l of a radial
    profile times _{spin}Y_{l m}(mu):

        psi = sum_l W(r) sum_k psi_coefficients[l, k] T_k(x(r)) Y_lm(mu),

    and the same for v with v_coefficients (window_chebyshev_profile gives
    W and x). Deterministic: a run is rebuilt exactly from its coefficients.

    Parameters
    ----------
    grid  : Grid
    ells  : sequence of l values (length n_ell)
    m     : azimuthal number
    psi_coefficients, v_coefficients : arrays of shape (n_ell, n_radial),
        real or complex. All zeros for v gives time-symmetric data.
    r_inner, r_outer : float, radial support (keep r_inner outside the horizon)

    On the spectral angular grid the data must be representable: m has to be
    the grid's m, and every l one of the grid's basis functions (grid.ell);
    otherwise a ValueError is raised, because the grid would hold a different
    function (an l above the basis shows up as the lower l of the basis).

    Returns
    -------
    (psi, v), complex128 arrays of shape grid.shape
    """
    psi_coefficients = np.atleast_2d(psi_coefficients)
    v_coefficients = np.atleast_2d(v_coefficients)
    if psi_coefficients.shape[0] != len(ells) or v_coefficients.shape[0] != len(ells):
        raise ValueError("coefficient arrays need one row per l in ells")
    lowest_ell = max(abs(m), abs(spin))
    too_low = [ell for ell in ells if ell < lowest_ell]
    if too_low:
        raise ValueError(f"l={too_low} is below max(|m|, |spin|) = {lowest_ell}: there is no "
                         f"spin {spin} harmonic with that l for m={m}")
    if grid.angular_mode == "spectral":
        if m != grid.m:
            raise ValueError(f"the spectral angular grid was built for m={grid.m}, got m={m}")
        missing = [ell for ell in ells if ell not in grid.ell]
        if missing:
            raise ValueError(f"l={missing} is above the grid's angular basis "
                             f"(l = {int(grid.ell[0])}..{int(grid.ell[-1])}); increase Nmu")
    psi = np.zeros(grid.shape, dtype=complex)
    v = np.zeros(grid.shape, dtype=complex)
    for ell, psi_row, v_row in zip(ells, psi_coefficients, v_coefficients):
        angular = swsh(spin, ell, m, grid.MU)
        psi += window_chebyshev_profile(psi_row, grid.R, r_inner, r_outer)[0] * angular
        v += window_chebyshev_profile(v_row, grid.R, r_inner, r_outer)[0] * angular
    return psi, v


def _draw_with_covariance(generator, covariance, shape, v_amplitude):
    """Zero-mean Gaussian (psi_coefficients, v_coefficients) of the given shape
    with the given covariance; see random_mode_data for the two layouts."""
    n_coefficients = shape[0] * shape[1]
    if covariance.shape == (n_coefficients, n_coefficients):
        zero_mean = np.zeros(n_coefficients)
        psi_flat = generator.multivariate_normal(zero_mean, covariance, check_valid="raise")
        v_flat = generator.multivariate_normal(zero_mean, covariance, check_valid="raise")
        return psi_flat.reshape(shape), v_flat.reshape(shape) * v_amplitude
    if covariance.shape == (2 * n_coefficients, 2 * n_coefficients):
        joint = generator.multivariate_normal(np.zeros(2 * n_coefficients), covariance,
                                              check_valid="raise")
        return joint[:n_coefficients].reshape(shape), joint[n_coefficients:].reshape(shape)
    raise ValueError(f"covariance must have shape ({n_coefficients}, {n_coefficients}) or "
                     f"({2 * n_coefficients}, {2 * n_coefficients}) for {shape[0]} l values "
                     f"and {shape[1]} radial terms, got {covariance.shape}")


def random_mode_data(grid, ells, m, n_radial, r_inner, r_outer, decay=None,
                     ell_amplitudes=None, v_amplitude=None, covariance=None,
                     seed=None, spin=-2):
    """Random initial data: mode_data with real Gaussian coefficients of zero mean.

    By default the coefficients are independent,

        psi_coefficients[l, k] ~ N(0, 1) * s_l * exp(-k / decay),
        v_coefficients[l, k]   ~ N(0, 1) * s_l * exp(-k / decay) * v_amplitude,

    k = 0 .. n_radial - 1. `decay` (default 4) sets how fast the Chebyshev
    spectrum falls off (larger: rougher data), `ell_amplitudes` the scale s_l
    of each l (default 1; one value per l in ells), and `v_amplitude`
    (default 1) the size of v = d_t psi relative to psi (0 gives
    time-symmetric data). The highest
    degree n_radial - 1 fixes the finest radial scale, about
    (r_outer - r_inner) / n_radial, so choose n_radial for the grid spacing
    in the support.

    `covariance` replaces that by a multivariate Gaussian with the given
    covariance matrix (symmetric, positive semi-definite). With
    N = len(ells) * n_radial and the coefficients of one field flattened as
    index = l_index * n_radial + k (psi_coefficients.ravel()):

      shape (N, N)    psi and v are drawn independently, each with this
                      covariance; v is then multiplied by v_amplitude;
      shape (2N, 2N)  covariance of the joint vector
                      [psi_coefficients.ravel(), v_coefficients.ravel()],
                      which also sets the correlation between psi and v
                      (v_amplitude has no meaning here).

    The covariance replaces decay and ell_amplitudes, so passing either of
    them together with covariance raises ValueError, as does v_amplitude
    with a (2N, 2N) covariance: an option that would silently do nothing
    is refused.

    Returns
    -------
    psi, v : complex128 arrays of shape grid.shape
    coefficients : dict with "psi" and "v" (each (n_ell, n_radial)) and the
        arguments needed to rebuild the data with mode_data
    """
    generator = np.random.default_rng(seed)
    shape = (len(ells), n_radial)
    if covariance is not None:
        covariance = np.asarray(covariance, dtype=float)
        unused = [name for name, value in (("decay", decay), ("ell_amplitudes", ell_amplitudes))
                  if value is not None]
        if v_amplitude is not None and covariance.shape[0] == 2 * shape[0] * shape[1]:
            unused.append("v_amplitude")
        if unused:
            raise ValueError(f"{', '.join(unused)} cannot be combined with this covariance, "
                             f"which already fixes the size of the coefficients")
    decay = 4.0 if decay is None else decay
    v_amplitude = 1.0 if v_amplitude is None else v_amplitude
    if covariance is None:
        ell_scale = np.ones(len(ells)) if ell_amplitudes is None else np.asarray(ell_amplitudes, float)
        if ell_scale.shape != (len(ells),):
            raise ValueError(f"ell_amplitudes needs one value per l in ells ({len(ells)}), "
                             f"got shape {ell_scale.shape}")
        spectrum = ell_scale[:, None] * np.exp(-np.arange(n_radial) / decay)[None, :]
        psi_coefficients = generator.standard_normal(shape) * spectrum
        v_coefficients = generator.standard_normal(shape) * spectrum * v_amplitude
    else:
        psi_coefficients, v_coefficients = _draw_with_covariance(
            generator, covariance, shape, v_amplitude)
    psi, v = mode_data(grid, ells, m, psi_coefficients, v_coefficients, r_inner, r_outer, spin)
    coefficients = dict(psi=psi_coefficients, v=v_coefficients, ells=tuple(ells), m=m,
                        r_inner=r_inner, r_outer=r_outer, spin=spin)
    return psi, v, coefficients
