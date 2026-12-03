"""QNM excitation coefficients from the radial Green's function (pyteukolsky.excitation)."""
import numpy as np
import pytest

from pyteukolsky import Grid, TeukolskyRHS, Evolution, mode_data, swsh, window_chebyshev_profile
from pyteukolsky.excitation import (horizon_series, regular_solution, outgoing_solution,
                                    scaled_wronskian, wronskian_derivative,
                                    excitation_coefficient)

# Schwarzschild s = -2 QNM frequencies (M = 1, exp(-i omega t)), from the qnm package
QNM_FREQUENCIES = {
    2: [0.37367168441804177 - 0.08896231568893546j,
        0.34671099687916285 - 0.27391487529123504j,
        0.30105345461250427 - 0.47827698322307044j],
    3: [0.5994432884374902 - 0.09270304794494749j,
        0.5826438030333005 - 0.28129811343504457j,
        0.5516849007784522 - 0.47909275096696236j],
    4: [0.8091783775322389 - 0.09416396098892284j,
        0.7966315320345002 - 0.28433434940484015j,
        0.7727095326067086 - 0.4799081751211629j],
}
GENERIC_FREQUENCY = 0.5 - 0.15j


def residual_of_radial_equation(omega, ell, r, value, slope, second):
    lam = (ell - 2) * (ell + 3)
    delta = r * r - 2 * r
    return (delta * second + ((6 * r - 6) - 4j * omega * r) * slope
            + ((r * r + 2 * r) * omega**2 - 1j * omega * (4 * r + 6) - lam) * value)


@pytest.mark.parametrize("ell", [2, 4])
def test_horizon_series_solves_radial_equation(ell):
    """Summed with its second derivative, the series about r = 2 satisfies the
    homogeneous equation to round-off inside its radius of convergence."""
    a = horizon_series(GENERIC_FREQUENCY, ell)
    k = np.arange(len(a))
    for r in (2.1, 2.5, 3.0):
        x = r - 2
        value = np.sum(a * x**k)
        slope = np.sum(a[1:] * k[1:] * x ** (k[1:] - 1))
        second = np.sum(a[2:] * k[2:] * (k[2:] - 1) * x ** (k[2:] - 2))
        scale = abs(value) * (r * r + 2 * r) * abs(GENERIC_FREQUENCY) ** 2
        assert abs(residual_of_radial_equation(GENERIC_FREQUENCY, ell, r, value, slope, second)) < 1e-11 * scale


def test_regular_solution_does_not_depend_on_switch_radius():
    """Summing the series further or integrating from closer in gives the same R_in."""
    r_grid = np.array([3.0, 6.0, 15.0])
    values_a, slopes_a = regular_solution(GENERIC_FREQUENCY, 3, r_grid, r_series=2.3)
    values_b, slopes_b = regular_solution(GENERIC_FREQUENCY, 3, r_grid, r_series=2.9)
    assert np.allclose(values_a, values_b, rtol=1e-9, atol=0)
    assert np.allclose(slopes_a, slopes_b, rtol=1e-9, atol=0)


def test_outgoing_solution_does_not_depend_on_ray_length():
    near = outgoing_solution(GENERIC_FREQUENCY, 2, 6.0, ray_length=100.0)
    far = outgoing_solution(GENERIC_FREQUENCY, 2, 6.0, ray_length=200.0)
    assert np.allclose(near, far, rtol=1e-9, atol=0)


@pytest.mark.parametrize("ell", [2, 3])
def test_scaled_wronskian_does_not_depend_on_matching_radius(ell):
    values = [scaled_wronskian(GENERIC_FREQUENCY, ell, r_match) for r_match in (3.0, 4.0, 8.0)]
    assert np.allclose(values, values[0], rtol=1e-8, atol=0)


@pytest.mark.parametrize("ell", [2, 3, 4])
def test_scaled_wronskian_vanishes_at_qnm_frequencies(ell):
    for omega_n in QNM_FREQUENCIES[ell][:2]:
        near_mode = abs(scaled_wronskian(omega_n, ell))
        off_mode = abs(scaled_wronskian(omega_n + 0.02, ell))
        assert near_mode < 1e-6 * off_mode


def test_wronskian_derivative_matches_finite_difference():
    omega_n = QNM_FREQUENCIES[2][0]
    step = 1e-5          # the centred difference has error of order step^2
    difference = (scaled_wronskian(omega_n + step, 2) - scaled_wronskian(omega_n - step, 2)) / (2 * step)
    assert abs(wronskian_derivative(omega_n, 2) / difference - 1) < 1e-6


@pytest.mark.parametrize("ell", [2, 4])
def test_fundamental_amplitude_matches_evolution_at_finite_radius(ell):
    """Evolve Chebyshev initial data supported in [3, 12] and record the l-coefficient
    at r = 30. After the start of the fit window the field there is
    2 Re[sum_n C_n R_up(omega_n, 30) exp(-i omega_n t)] up to the tail; the fitted
    n = 0 coefficient must agree with C_n R_up. (At t = 90 the difference is about
    1e-4 for l = 2, set by the tail, and a few 1e-6 for l = 4.)"""
    m, r_inner, r_outer, r_detector = 2, 3.0, 12.0, 30.0
    coefficients = np.random.default_rng(1).standard_normal(8) * np.exp(-np.arange(8) / 3)
    probe = Grid(1.997, 400.0, Nmu=4, Nr=10, rmap="loguniform", r_transition=20.0)
    n_radial = int(round((probe.x_of_r(400.0) - probe.x_of_r(1.997)) / (0.25 / 20.0)))
    grid = Grid(1.997, 400.0, Nmu=6, Nr=n_radial, order=4, rmap="loguniform",
                r_transition=20.0, angular="spectral", m=m)
    psi, v = mode_data(grid, [ell], m, coefficients[None, :], np.zeros((1, 8)), r_inner, r_outer)
    try:
        import numba  # noqa: F401
        backend = "numba"
    except ImportError:
        backend = "numpy"
    evo = Evolution(TeukolskyRHS(grid, 1.0, 0.0, m, dissipation=0.1, one_sided_horizon=True,
                                 backend=backend))
    evo.set_state(psi, v)
    evo.add_detector(r_detector, npoints=6)
    evo.evolve(170.0, cfl=0.4, record_every=4)
    harmonic = swsh(-2, ell, m, grid.mu_interior)
    signal = ((2 * np.pi * grid.mu_weights * harmonic) @ evo.waveforms[r_detector].T).real

    r_grid = np.linspace(r_inner, r_outer, 8001)
    profile, slope = window_chebyshev_profile(coefficients, r_grid, r_inner, r_outer)
    frequencies = QNM_FREQUENCIES[ell]
    predicted = (excitation_coefficient(frequencies[0], ell, r_grid, profile, slope, 0 * r_grid)
                 * outgoing_solution(frequencies[0], ell, r_detector)[0])

    window = evo.times >= 90.0
    t = evo.times[window]
    columns = []
    for omega in frequencies:
        columns += [np.exp(-1j * omega * t), np.exp(1j * np.conj(omega) * t)]
    fitted = np.linalg.lstsq(np.array(columns).T, signal[window].astype(complex), rcond=None)[0][0]
    assert abs(fitted / predicted - 1) < 5e-4
