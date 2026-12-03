"""Tests for the spectral angular grid, the log-uniform radial map and the
higher-order detector interpolation."""

import importlib.util
import os
from math import factorial

import numpy as np
import pytest

from pyteukolsky import (Grid, TeukolskyRHS, Evolution, swsh, gaussian_pulse,
                         project_swsh, fit_qnm_frequency)

SCHWARZSCHILD_L2_FREQUENCY = 0.373672 - 0.088962j


# ----------------------------------------------------------------------
# Spin-weighted harmonics
# ----------------------------------------------------------------------

def _swsh_wigner_sum(ell, m, mu):
    """The explicit Wigner-d sum swsh() used before (accurate for low ell);
    kept here as an independent reference for the values and signs."""
    m_prime = 2
    half_cos = np.sqrt((1.0 + mu) / 2.0)
    half_sin = np.sqrt((1.0 - mu) / 2.0)
    prefactor = np.sqrt(float(factorial(ell + m_prime) * factorial(ell - m_prime)
                              * factorial(ell + m) * factorial(ell - m)))
    total = np.zeros_like(mu)
    for k in range(max(0, m_prime - m), min(ell + m_prime, ell - m) + 1):
        denominator = (factorial(ell + m_prime - k) * factorial(k)
                       * factorial(ell - m - k) * factorial(k - m_prime + m))
        total += ((-1.0)**k * prefactor / float(denominator)
                  * half_cos**(2 * ell - 2 * k + m_prime - m) * half_sin**(2 * k - m_prime + m))
    return np.sqrt((2 * ell + 1) / (4.0 * np.pi)) * total


def test_swsh_matches_wigner_sum_at_low_ell():
    mu = np.linspace(-0.999, 0.999, 41)
    for ell in range(2, 11):
        for m in range(-ell, ell + 1):
            assert np.allclose(swsh(-2, ell, m, mu), _swsh_wigner_sum(ell, m, mu),
                               rtol=0, atol=1e-12), (ell, m)


def test_swsh_high_ell_projects_onto_one_mode():
    """A high-l harmonic in the basis projects to zero on all the other basis
    functions (with the old alternating Wigner sum those projections were
    about 4e-3)."""
    m, n_nodes, ell = 2, 52, 50
    grid = Grid(1.9, 50.0, Nmu=n_nodes, Nr=20, angular="spectral", m=m)
    coefficients = grid.to_modes(swsh(-2, ell, m, grid.mu_interior))
    mode_index = ell - grid.ell[0]
    assert np.isclose(abs(coefficients[mode_index]), 1.0, atol=1e-12)
    coefficients[mode_index] = 0.0
    assert np.max(np.abs(coefficients)) < 1e-12


# ----------------------------------------------------------------------
# Spectral angular basis
# ----------------------------------------------------------------------

@pytest.mark.parametrize("m", [2, 0, -1, 3, -3])
def test_spectral_basis_matches_swsh(m):
    """The basis spans _{-2}Y_lm and the quadrature projects them exactly."""
    n_nodes = 12
    grid = Grid(1.9, 50.0, Nmu=n_nodes, Nr=20, angular="spectral", m=m)
    mu = grid.mu_interior
    min_ell = max(abs(m), 2)
    assert np.array_equal(grid.ell, min_ell + np.arange(n_nodes))
    for ell in range(min_ell, min_ell + 6):
        harmonic = swsh(-2, ell, m, mu)
        # norm on the sphere: 2 pi int |Y|^2 dmu = 1
        assert np.isclose(2 * np.pi * np.sum(grid.mu_weights * harmonic**2), 1.0, atol=1e-12)
        coefficients = grid.to_modes(harmonic)
        mode_index = ell - min_ell
        assert np.isclose(abs(coefficients[mode_index]), 1.0, atol=1e-12)
        coefficients[mode_index] = 0.0
        assert np.max(np.abs(coefficients)) < 1e-12
        # projections against the other harmonics vanish
        for other_ell in range(min_ell, min_ell + 6):
            if other_ell != ell:
                other_harmonic = swsh(-2, other_ell, m, mu)
                assert abs(project_swsh(harmonic, mu, other_harmonic, grid.mu_weights)) < 1e-12


@pytest.mark.parametrize("m", [2, 0, -2, 4])
def test_spectral_angular_operator_eigenvalues(m):
    """angular - V on _{-2}Y_lm gives -(l-2)(l+3) _{-2}Y_lm, to round-off."""
    grid = Grid(1.9, 50.0, Nmu=16, Nr=20, angular="spectral", m=m)
    rhs = TeukolskyRHS(grid, 1.0, 0.0, m)
    mu = grid.mu_interior
    for ell in range(max(abs(m), 2), max(abs(m), 2) + 6):
        harmonic = swsh(-2, ell, m, mu)
        operator_on_harmonic = (rhs.ang_matrix @ harmonic).real
        assert np.allclose(operator_on_harmonic, -(ell - 2) * (ell + 3) * harmonic,
                           atol=1e-10 * max(1, ell**2))


def test_cfl_includes_angular_filter_damping():
    """A strong filter limits the step: dt * rate stays inside RK4's
    stability interval, and the filtered top mode decays instead of growing."""
    m, angular_filter = 2, 200.0
    grid = Grid(1.9, 50.0, Nmu=6, Nr=20, angular="spectral", m=m)
    rhs = TeukolskyRHS(grid, 1.0, 0.0, m, angular_filter=angular_filter)
    evo = Evolution(rhs)
    dt = evo.cfl_dt(1.0)
    assert dt * angular_filter <= 2.0 + 1e-12
    top_mode = np.outer(grid.from_modes(np.eye(grid.Nmu)[-1]), np.ones(grid.Nr + 2 * grid.ghost))
    evo.set_state(top_mode.astype(complex), np.zeros(grid.shape, dtype=complex))
    evo.advance(40, dt)
    assert np.max(np.abs(evo.psi[grid.interior])) < np.max(np.abs(top_mode))


def test_run_record_includes_angular_filter():
    grid = Grid(1.9, 50.0, Nmu=6, Nr=20, angular="spectral", m=2)
    run_records = [Evolution(TeukolskyRHS(grid, 1.0, 0.0, 2, angular_filter=rate,
                                          angular_filter_order=order)).provenance()
                   for rate, order in ((0.1, 16), (0.2, 16), (0.1, 8))]
    assert [record["angular_filter"] for record in run_records] == [0.1, 0.2, 0.1]
    assert [record["angular_filter_order"] for record in run_records] == [16, 16, 8]
    fd_grid = Grid(1.9, 50.0, Nmu=6, Nr=20)
    assert "angular_filter" not in Evolution(TeukolskyRHS(fd_grid, 1.0, 0.0, 2)).provenance()


def test_plot_waveforms_projection_uses_saved_weights():
    pytest.importorskip("matplotlib")   # plot_waveforms.py imports it; it is the "plot" extra
    path = os.path.join(os.path.dirname(__file__), "..", "scripts", "plot_waveforms.py")
    spec = importlib.util.spec_from_file_location("plot_waveforms", path)
    plot_waveforms = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plot_waveforms)
    grid = Grid(1.9, 50.0, Nmu=10, Nr=20, angular="spectral", m=2)
    mu = grid.mu_interior
    waveform = np.tile(swsh(-2, 3, 2, mu), (4, 1)).astype(complex)   # (Nt, Nmu)
    projected = plot_waveforms.project_mode(waveform, mu, -2, 3, 2, weights=grid.mu_weights)
    # project_swsh integrates over mu only: a unit harmonic gives 1/(2 pi)
    assert np.allclose(projected, 1.0 / (2.0 * np.pi), atol=1e-12)


# ----------------------------------------------------------------------
# Log-uniform radial map
# ----------------------------------------------------------------------

def test_loguniform_map_roundtrip_and_derivatives():
    grid = Grid(1.9, 2000.0, Nmu=8, Nr=400, rmap="loguniform", r_transition=20.0)
    x = grid._x
    assert np.allclose(grid.x_of_r(grid.r), x, rtol=0, atol=1e-11)
    assert np.isclose(grid.r[grid.ghost], grid.r_of_x(grid.x_of_r(1.9) + 0.5 * grid.dx))
    # drdx against centered differences of r(x)
    first_step = 1e-4
    radius_plus, radius_minus = grid.r_of_x(x + first_step), grid.r_of_x(x - first_step)
    assert np.allclose(grid.drdx, (radius_plus - radius_minus) / (2 * first_step), rtol=1e-7)

    # d2rdx2 = d(drdx)/dx; difference drdx itself to avoid round-off in r
    def drdx_at_radius(r):
        return r * grid.r_transition / (r + grid.r_transition)

    second_step = 1e-3
    numerical_d2rdx2 = (drdx_at_radius(grid.r_of_x(x + second_step))
                        - drdx_at_radius(grid.r_of_x(x - second_step))) / (2 * second_step)
    assert np.allclose(grid.d2rdx2, numerical_d2rdx2, rtol=1e-6)
    # far-zone spacing tends to r_t * dx
    assert np.isclose(grid.dr_cell[-1], 20.0 * grid.dx, rtol=0.02)
    # near-horizon spacing is log-like
    assert np.isclose(grid.dr_cell[0], grid.r[grid.ghost] * grid.dx, rtol=0.15)


def test_loguniform_derivatives_converge_4th_order():
    def radial_profile(r):
        return np.sin(0.4 * r) * np.exp(-r / 300.0)

    def exact_derivative(r):
        return (0.4 * np.cos(0.4 * r) - np.sin(0.4 * r) / 300.0) * np.exp(-r / 300.0)

    errors = []
    for Nr in (800, 1600):
        grid = Grid(1.9, 600.0, Nmu=4, Nr=Nr, order=4, rmap="loguniform", r_transition=20.0)
        comparison_columns = slice(2 * grid.ghost, -2 * grid.ghost)
        sampled_field = np.broadcast_to(radial_profile(grid.r), grid.shape).astype(complex)
        numerical_derivative = grid.dr(sampled_field)[0, comparison_columns].real
        errors.append(np.max(np.abs(numerical_derivative
                                    - exact_derivative(grid.r[comparison_columns]))))
    rate = np.log2(errors[0] / errors[1])
    assert rate > 3.6, (errors, rate)


# ----------------------------------------------------------------------
# Detector interpolation
# ----------------------------------------------------------------------

@pytest.mark.parametrize("rmap,r_transition", [("log", None), ("loguniform", 15.0)])
def test_detector_lagrange_exact_for_polynomial_in_x(rmap, r_transition):
    grid = Grid(1.9, 300.0, Nmu=6, Nr=300, order=4, rmap=rmap, r_transition=r_transition)
    evo = Evolution(TeukolskyRHS(grid, 1.0, 0.0, 2))
    r_extract = 73.3
    evo.add_detector(r_extract, npoints=6)
    _, radial_indices, weights = evo._detectors[0]

    def polynomial(x):
        return 1 + 2 * x - x**3 + 0.1 * x**5

    assert np.isclose(np.dot(weights, polynomial(grid._x[radial_indices])),
                      polynomial(grid.x_of_r(r_extract)), rtol=1e-11)


# ----------------------------------------------------------------------
# End to end: Schwarzschild l = m = 2 fundamental QNM
# ----------------------------------------------------------------------

def test_spectral_schwarzschild_qnm():
    """Short run with the spectral angular grid and the log-uniform map;
    the l=2 n=0 frequency to 0.5% (real) and 1% (imaginary);
    test_validation.py allows 5% and 17%."""
    M, m = 1.0, 2
    grid = Grid(1.9, 300.0, Nmu=8, Nr=500, order=4, angular="spectral", m=m,
                rmap="loguniform", r_transition=20.0)
    rhs = TeukolskyRHS(grid, M, 0.0, m, dissipation=0.1, one_sided_horizon=True)
    evo = Evolution(rhs)
    evo.set_state(gaussian_pulse(grid, r0=10.0, sigma_r=2.0, ell=2, m=m),
                  np.zeros(grid.shape, dtype=complex))
    evo.add_detector(30.0, npoints=6)
    evo.evolve(130.0, cfl=0.4)
    mu = grid.mu_interior
    projected_waveform = project_swsh(evo.waveforms[30.0], mu, swsh(-2, 2, m, mu),
                                      grid.mu_weights).real
    # window after the overtones have decayed (as in test_validation.py)
    oscillation_frequency, damping_frequency = fit_qnm_frequency(
        evo.times, projected_waveform, 90.0, 130.0)
    expected = SCHWARZSCHILD_L2_FREQUENCY
    assert abs(oscillation_frequency - expected.real) / expected.real < 0.005
    assert abs(damping_frequency - expected.imag) / abs(expected.imag) < 0.01


def test_swsh_finite_at_high_degree():
    """swsh multiplies its prefactor and the sin, cos powers as logarithms, so
    l = m = 1100 does not overflow."""
    ell = 1100
    value = swsh(-2, ell, ell, np.array([-1.0, 0.0, 0.5, 1.0]))
    assert np.all(np.isfinite(value))
    # |d^l_{m'm}| <= 1, so |Y| <= sqrt((2l + 1) / 4 pi); the equator value is O(that bound)
    bound = np.sqrt((2 * ell + 1) / (4 * np.pi))
    assert np.all(np.abs(value) <= bound * (1 + 1e-12))
    assert abs(value[1]) > 1e-3 * bound


def test_cfl_ignores_filter_that_damps_nothing():
    """With one angular node the filter profile is zero, so it must not limit dt."""
    grid = Grid(1.9, 50.0, Nmu=1, Nr=20, angular="spectral", m=2)
    plain = Evolution(TeukolskyRHS(grid, 1.0, 0.0, 2)).cfl_dt()
    filtered = Evolution(TeukolskyRHS(grid, 1.0, 0.0, 2, angular_filter=1e8)).cfl_dt()
    assert filtered == plain


def test_project_swsh_without_weights_rejects_nonuniform_mu():
    """The midpoint rule needs a uniform mu grid; on the spectral grid the
    caller must pass grid.mu_weights."""
    grid = Grid(1.9, 50.0, Nmu=8, Nr=10, angular="spectral", m=2)
    mu = grid.mu_interior
    harmonic = swsh(-2, 2, 2, mu)
    with pytest.raises(ValueError, match="mu_weights"):
        project_swsh(harmonic, mu, harmonic)
    assert project_swsh(harmonic, mu, harmonic, grid.mu_weights) == pytest.approx(1 / (2 * np.pi))


def test_snapshot_metadata_has_spectral_weights(tmp_path):
    """SnapshotWriter saves mu_weights on the spectral grid, so the snapshots
    can be projected onto the harmonics from the files alone."""
    from pyteukolsky.evolve import SnapshotWriter
    m = 2
    grid = Grid(1.9, 50.0, Nmu=8, Nr=40, angular="spectral", m=m)
    evo = Evolution(TeukolskyRHS(grid, 1.0, 0.0, m))
    psi = gaussian_pulse(grid, 8.0, 1.0, ell=3, m=m)
    evo.set_state(psi, np.zeros_like(psi))
    writer = SnapshotWriter(str(tmp_path / "snap"), grid, 1, dtype=np.complex128)
    writer.write(0.0, evo.psi)
    writer.close()
    meta = np.load(tmp_path / "snap_meta.npz")
    snapshot = np.load(tmp_path / "snap_psi.npy")[0]
    assert np.array_equal(meta["mu_weights"], grid.mu_weights)
    l3_profile = project_swsh(snapshot.T, meta["mu_grid"], swsh(-2, 3, m, meta["mu_grid"]),
                              meta["mu_weights"])
    expected = project_swsh(psi[grid.interior].T, grid.mu_interior,
                            swsh(-2, 3, m, grid.mu_interior), grid.mu_weights)
    assert np.max(np.abs(l3_profile - expected)) <= 1e-12 * np.max(np.abs(expected))
    l2_profile = project_swsh(snapshot.T, meta["mu_grid"], swsh(-2, 2, m, meta["mu_grid"]),
                              meta["mu_weights"])
    assert np.max(np.abs(l2_profile)) <= 1e-12 * np.max(np.abs(expected))
