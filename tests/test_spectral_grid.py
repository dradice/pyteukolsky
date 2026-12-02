"""Tests for the spectral angular grid, the log-uniform radial map and the
higher-order detector interpolation."""

import numpy as np
import pytest

from pyteukolsky import (Grid, TeukolskyRHS, Evolution, swsh, gaussian_pulse,
                         project_swsh, fit_qnm_frequency)


# ----------------------------------------------------------------------
# Spectral angular basis
# ----------------------------------------------------------------------

@pytest.mark.parametrize("m", [2, 0, -1, 3, -3])
def test_spectral_basis_matches_swsh(m):
    """The basis spans _{-2}Y_lm and the quadrature projects them exactly."""
    N = 12
    g = Grid(1.9, 50.0, Nmu=N, Nr=20, angular="spectral", m=m)
    mu = g.mu_interior
    lmin = max(abs(m), 2)
    assert np.array_equal(g.ell, lmin + np.arange(N))
    for l in range(lmin, lmin + 6):
        Y = swsh(-2, l, m, mu)
        # norm on the sphere: 2 pi int |Y|^2 dmu = 1
        assert np.isclose(2 * np.pi * np.sum(g.mu_weights * Y**2), 1.0, atol=1e-12)
        c = g.to_modes(Y)
        k = l - lmin
        assert np.isclose(abs(c[k]), 1.0, atol=1e-12)
        c[k] = 0.0
        assert np.max(np.abs(c)) < 1e-12
        # projections against the other harmonics vanish
        for lp in range(lmin, lmin + 6):
            if lp != l:
                Yp = swsh(-2, lp, m, mu)
                assert abs(project_swsh(Y, mu, Yp, g.mu_weights)) < 1e-12


@pytest.mark.parametrize("m", [2, 0, -2, 4])
def test_spectral_angular_operator_eigenvalues(m):
    """angular - V on _{-2}Y_lm gives -(l-2)(l+3) _{-2}Y_lm, to round-off."""
    N = 16
    g = Grid(1.9, 50.0, Nmu=N, Nr=20, angular="spectral", m=m)
    rhs = TeukolskyRHS(g, 1.0, 0.0, m)
    mu = g.mu_interior
    for l in range(max(abs(m), 2), max(abs(m), 2) + 6):
        Y = swsh(-2, l, m, mu)
        LY = (rhs.ang_matrix @ Y).real
        assert np.allclose(LY, -(l - 2) * (l + 3) * Y, atol=1e-10 * max(1, l**2))


# ----------------------------------------------------------------------
# Log-uniform radial map
# ----------------------------------------------------------------------

def test_loguniform_map_roundtrip_and_derivatives():
    g = Grid(1.9, 2000.0, Nmu=8, Nr=400, rmap="loguniform", r_transition=20.0)
    x = g._x
    assert np.allclose(g.x_of_r(g.r), x, rtol=0, atol=1e-11)
    assert np.isclose(g.r[g.ghost] , g.r_of_x(g.x_of_r(1.9) + 0.5 * g.dx))
    # drdx and d2rdx2 against centered differences of r(x)
    h = 1e-4
    rp, rm = g.r_of_x(x + h), g.r_of_x(x - h)
    assert np.allclose(g.drdx, (rp - rm) / (2 * h), rtol=1e-7)
    # d2rdx2 = d(drdx)/dx; difference drdx itself to avoid round-off in r
    rt = g.r_transition
    dfun = lambda r: r * rt / (r + rt)
    h = 1e-3
    assert np.allclose(g.d2rdx2, (dfun(g.r_of_x(x + h)) - dfun(g.r_of_x(x - h))) / (2 * h),
                       rtol=1e-6)
    # far-zone spacing tends to r_t * dx
    assert np.isclose(g.dr_cell[-1], 20.0 * g.dx, rtol=0.02)
    # near-horizon spacing is log-like
    assert np.isclose(g.dr_cell[0], g.r[g.ghost] * g.dx, rtol=0.15)


def test_loguniform_derivatives_converge_4th_order():
    f = lambda r: np.sin(0.4 * r) * np.exp(-r / 300.0)
    fr = lambda r: (0.4 * np.cos(0.4 * r) - np.sin(0.4 * r) / 300.0) * np.exp(-r / 300.0)
    errs = []
    for Nr in (800, 1600):
        g = Grid(1.9, 600.0, Nmu=4, Nr=Nr, order=4,
                 rmap="loguniform", r_transition=20.0)
        F = np.broadcast_to(f(g.r), g.shape).astype(complex).copy()
        d = g.dr(F)[0, 2 * g.ghost:-2 * g.ghost].real
        errs.append(np.max(np.abs(d - fr(g.r[2 * g.ghost:-2 * g.ghost]))))
    rate = np.log2(errs[0] / errs[1])
    assert rate > 3.6, (errs, rate)


# ----------------------------------------------------------------------
# Detector interpolation
# ----------------------------------------------------------------------

@pytest.mark.parametrize("rmap,rt", [("log", None), ("loguniform", 15.0)])
def test_detector_lagrange_exact_for_polynomial_in_x(rmap, rt):
    g = Grid(1.9, 300.0, Nmu=6, Nr=300, order=4, rmap=rmap, r_transition=rt)
    rhs = TeukolskyRHS(g, 1.0, 0.0, 2)
    evo = Evolution(rhs)
    r_ext = 73.3
    evo.add_detector(r_ext, npoints=6)
    _, idx, w = evo._detectors[0]
    xe = g.x_of_r(r_ext)
    p = lambda x: 1 + 2 * x - x**3 + 0.1 * x**5
    assert np.isclose(np.dot(w, p(g._x[idx])), p(xe), rtol=1e-11)


# ----------------------------------------------------------------------
# End to end: Schwarzschild l = m = 2 fundamental QNM
# ----------------------------------------------------------------------

def test_spectral_schwarzschild_qnm():
    """Short run with the spectral angular grid and the log-uniform map;
    the l=2 n=0 frequency (0.37367 - 0.08896i) to 0.5% (real) and 1%
    (imaginary); test_validation.py allows 5% and 17%."""
    M, m = 1.0, 2
    g = Grid(1.9, 300.0, Nmu=8, Nr=500, order=4, angular="spectral", m=m,
             rmap="loguniform", r_transition=20.0)
    rhs = TeukolskyRHS(g, M, 0.0, m, dissipation=0.1, one_sided_horizon=True)
    evo = Evolution(rhs)
    psi0 = gaussian_pulse(g, r0=10.0, sigma_r=2.0, ell=2, m=m)
    evo.set_state(psi0, np.zeros(g.shape, dtype=complex))
    evo.add_detector(30.0, npoints=6)
    evo.evolve(130.0, cfl=0.4)
    mu = g.mu_interior
    y = project_swsh(evo.waveforms[30.0], mu, swsh(-2, 2, m, mu), g.mu_weights).real
    # window after the overtones have decayed (as in test_validation.py)
    wr, wi = fit_qnm_frequency(evo.times, y, 90.0, 130.0)
    assert abs(wr - 0.373672) / 0.373672 < 0.005
    assert abs(wi + 0.088962) / 0.088962 < 0.01
