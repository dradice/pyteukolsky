"""QNM excitation coefficients from the radial Green's function (pyteukolsky.excitation)."""
import numpy as np
import pytest

from pyteukolsky import Grid, TeukolskyRHS, Evolution, mode_data, swsh, window_chebyshev_profile
from pyteukolsky.excitation import (horizon_series, regular_solution, outgoing_solution,
                                    outgoing_series, overlap, scaled_wronskian,
                                    wronskian_derivative, wronskian_zero_and_derivative,
                                    excitation_coefficient, mode_data_excitation,
                                    ringdown_signal, qnm_frequency, find_qnm_frequency,
                                    SCHWARZSCHILD_QNM_FREQUENCIES)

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
    v_coefficients = 0.3 * coefficients[::-1]        # v0 != 0, so its term in the source is tested
    psi, v = mode_data(grid, [ell], m, coefficients[None, :], v_coefficients[None, :],
                       r_inner, r_outer)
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
    initial_v, _ = window_chebyshev_profile(v_coefficients, r_grid, r_inner, r_outer)
    frequencies = QNM_FREQUENCIES[ell]
    predicted = (excitation_coefficient(frequencies[0], ell, r_grid, profile, slope, initial_v)
                 * outgoing_solution(frequencies[0], ell, r_detector)[0])

    window = evo.times >= 90.0
    t = evo.times[window]
    columns = []
    for omega in frequencies:
        columns += [np.exp(-1j * omega * t), np.exp(1j * np.conj(omega) * t)]
    fitted = np.linalg.lstsq(np.array(columns).T, signal[window].astype(complex), rcond=None)[0][0]
    assert abs(fitted / predicted - 1) < 5e-4


# ----------------------------------------------------------------------
# Built-in frequencies and the functions for mode_data
# ----------------------------------------------------------------------
def test_built_in_frequencies_match_the_reference_values():
    for ell, reference in QNM_FREQUENCIES.items():
        for n, omega in enumerate(reference):
            assert qnm_frequency(ell, n) == omega
    assert set(SCHWARZSCHILD_QNM_FREQUENCIES) == set(range(2, 9))
    assert all(len(row) == 6 for row in SCHWARZSCHILD_QNM_FREQUENCIES.values())


@pytest.mark.parametrize("ell,n", [(2, 0), (5, 1), (8, 2)])
def test_find_qnm_frequency_recovers_the_table_from_a_rough_guess(ell, n):
    """The zero of this module's own p W, started 1% away, is the tabulated
    frequency: an independent check of the table and of p W."""
    tabulated = qnm_frequency(ell, n)
    found = find_qnm_frequency(ell, tabulated * (1.01 + 0.005j))
    assert abs(found - tabulated) < 1e-9


def test_frequency_outside_the_table_needs_the_qnm_package():
    try:
        import qnm  # noqa: F401
    except ImportError:
        with pytest.raises(ValueError, match="qnm package"):
            qnm_frequency(9, 0)
    else:
        omega = qnm_frequency(9, 0)
        assert omega.real > qnm_frequency(8, 0).real and -0.1 < omega.imag < -0.09


def test_mode_data_excitation_matches_the_basic_function():
    """The convenience function gives excitation_coefficient of the same data."""
    r_inner, r_outer = 3.0, 12.0
    generator = np.random.default_rng(3)
    psi_coefficients = generator.standard_normal((2, 6))
    v_coefficients = 0.3 * generator.standard_normal((2, 6))
    result = mode_data_excitation((2, 3), psi_coefficients, v_coefficients, r_inner, r_outer,
                                  n_overtones=2)
    assert result["coefficients"].shape == result["frequencies"].shape == (2, 2)
    assert result["frequencies"][1, 1] == qnm_frequency(3, 1)
    r_grid = np.linspace(r_inner, r_outer, 4001)
    psi0, slope = window_chebyshev_profile(psi_coefficients[1], r_grid, r_inner, r_outer)
    v0, _ = window_chebyshev_profile(v_coefficients[1], r_grid, r_inner, r_outer)
    expected = excitation_coefficient(qnm_frequency(3, 1), 3, r_grid, psi0, slope, v0)
    assert result["coefficients"][1, 1] == expected
    # real data: the mirror mode has the conjugate coefficient
    assert np.array_equal(result["mirror_coefficients"], np.conj(result["coefficients"]))


def test_excitation_is_linear_and_mirror_coefficients_follow_for_complex_data():
    """Complex data d = d1 + i d2 with d1, d2 real: C(d) = C(d1) + i C(d2), and
    the mirror coefficient is conj(C(d1)) + i conj(C(d2))."""
    r_inner, r_outer = 3.0, 12.0
    generator = np.random.default_rng(4)
    real_part = generator.standard_normal((1, 5))
    imaginary_part = generator.standard_normal((1, 5))
    zero = np.zeros((1, 5))
    arguments = dict(r_inner=r_inner, r_outer=r_outer, n_overtones=1)
    first = mode_data_excitation((2,), real_part, zero, **arguments)["coefficients"][0, 0]
    second = mode_data_excitation((2,), imaginary_part, zero, **arguments)["coefficients"][0, 0]
    combined = mode_data_excitation((2,), real_part + 1j * imaginary_part, zero, **arguments)
    scale = abs(first) + abs(second)
    assert abs(combined["coefficients"][0, 0] - (first + 1j * second)) < 1e-10 * scale
    assert abs(combined["mirror_coefficients"][0, 0]
               - (np.conj(first) + 1j * np.conj(second))) < 1e-10 * scale


def test_mode_data_excitation_checks_its_arguments():
    with pytest.raises(ValueError, match="one row per l"):
        mode_data_excitation((2, 3), np.ones((1, 4)), np.ones((2, 4)), 3.0, 12.0)
    with pytest.raises(ValueError, match="r_inner"):
        mode_data_excitation((2,), np.ones((1, 4)), np.ones((1, 4)), 1.5, 12.0)
    with pytest.raises(ValueError, match="frequencies must have shape"):
        mode_data_excitation((2,), np.ones((1, 4)), np.ones((1, 4)), 3.0, 12.0,
                             n_overtones=2, frequencies=[[0.37 - 0.09j]])


def test_ringdown_signal_is_real_for_real_data_and_sums_the_modes():
    frequencies = np.array([qnm_frequency(2, 0), qnm_frequency(2, 1)])
    coefficients = np.array([1.0 + 2.0j, -0.5 + 0.1j])
    times = np.linspace(0.0, 20.0, 50)
    at_infinity = ringdown_signal(times, 2, frequencies, coefficients, np.conj(coefficients))
    expected = 2 * np.real(coefficients[0] * np.exp(-1j * frequencies[0] * times)
                           + coefficients[1] * np.exp(-1j * frequencies[1] * times))
    assert np.max(np.abs(at_infinity.imag)) < 1e-13 * np.max(np.abs(expected))
    assert np.allclose(at_infinity.real, expected, rtol=1e-12, atol=0)
    at_radius = ringdown_signal(times, 2, frequencies[:1], coefficients[:1],
                                np.conj(coefficients[:1]), radius=30.0)
    radial = outgoing_solution(complex(frequencies[0]), 2, 30.0)[0]
    assert np.allclose(at_radius, 2 * np.real(coefficients[0] * radial
                                              * np.exp(-1j * frequencies[0] * times)))
    # a radius inside the support of the data is rejected when r_outer is given
    with pytest.raises(ValueError, match="inside the support"):
        ringdown_signal(times, 2, frequencies[:1], coefficients[:1],
                        np.conj(coefficients[:1]), radius=5.0, r_outer=20.0)
    assert np.allclose(at_radius, ringdown_signal(times, 2, frequencies[:1], coefficients[:1],
                                                  np.conj(coefficients[:1]), radius=30.0, r_outer=20.0))


def test_qnm_excitation_script_agrees_with_the_evolved_run(tmp_path):
    """scripts/random_initial_data.py then scripts/qnm_excitation.py: the
    predicted n = 0 amplitude at r = 30 agrees with the fit to the run."""
    import importlib.util
    import os
    scripts = os.path.join(os.path.dirname(__file__), "..", "scripts")

    def load(name):
        spec = importlib.util.spec_from_file_location(name, os.path.join(scripts, name + ".py"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    run = load("random_initial_data").main(
        ["--ells", "2", "--r_outer", "12", "--n_radial", "8", "--seed", "1", "--rmax", "250",
         "--t_final", "130", "--r_extract", "30", "--stem", str(tmp_path / "run")])
    output = np.load(load("qnm_excitation").main([run, "--n_overtones", "3"]))
    assert output["coefficients"].shape == (1, 3)
    assert abs(output["fitted_l2_r30"] / output["predicted_l2_r30"] - 1) < 2e-3
    assert output["signal_l2_r30"].shape == output["times"].shape


# ----------------------------------------------------------------------
# Robustness (from a review of the module)
# ----------------------------------------------------------------------
def chebyshev_test_data(n_points=4001, r_inner=3.0, r_outer=12.0):
    coefficients = np.random.default_rng(1).standard_normal(8) * np.exp(-np.arange(8) / 3)
    r_grid = np.linspace(r_inner, r_outer, n_points)
    psi0, slope = window_chebyshev_profile(coefficients, r_grid, r_inner, r_outer)
    v0, _ = window_chebyshev_profile(0.3 * coefficients[::-1], r_grid, r_inner, r_outer)
    return r_grid, psi0, slope, v0


@pytest.mark.parametrize("decimals", [4, 3])
def test_rounded_frequency_gives_the_same_coefficient(decimals):
    """The zero of p W near the given frequency is located, so a frequency
    known to a few digits gives the coefficient of the exact one."""
    data = chebyshev_test_data()
    exact = excitation_coefficient(qnm_frequency(2, 0), 2, *data)
    rounded_frequency = complex(round(qnm_frequency(2, 0).real, decimals),
                                round(qnm_frequency(2, 0).imag, decimals))
    assert abs(excitation_coefficient(rounded_frequency, 2, *data) / exact - 1) < 1e-8
    zero, _ = wronskian_zero_and_derivative(rounded_frequency, 2)
    assert abs(zero - qnm_frequency(2, 0)) < 1e-10


def test_frequency_far_from_a_zero_is_rejected():
    data = chebyshev_test_data()
    with pytest.raises(ValueError, match="no zero of p W"):
        excitation_coefficient(0.37 - 0.09j, 2, *data)          # two decimals
    with pytest.raises(ValueError, match="no zero of p W"):
        wronskian_derivative(0.5 - 0.15j, 2)                     # not a QNM frequency


@pytest.mark.parametrize("ell,n", [(2, 3), (2, 5), (3, 4), (4, 5)])
def test_wronskian_vanishes_at_higher_overtones(ell, n):
    """With the default matching radius the overtones up to n = 5 are zeros."""
    omega_n = qnm_frequency(ell, n)
    assert abs(scaled_wronskian(omega_n, ell)) < 1e-6 * abs(scaled_wronskian(omega_n + 0.02, ell))


@pytest.mark.parametrize("omega", [0.5 - 0.05j, QNM_FREQUENCIES[2][2], -0.6 - 0.1j])
def test_outgoing_solution_normalisation_and_mirror_symmetry(omega):
    """r exp(-i omega h) R_up = 1 + e_1 (2/r) + O(1/r^2) with h = r + 4 ln(r/2), which
    fixes the normalisation behind "r psi contains C_n exp(-i omega_n u)"; and
    R_up(-conj omega) = conj R_up(omega)."""
    ell = 2
    e = outgoing_series(omega, ell)
    for radius in (500.0, 1000.0):
        value, _ = outgoing_solution(omega, ell, radius)
        scaled = radius * np.exp(-1j * omega * (radius + 4 * np.log(radius / 2))) * value
        assert abs(scaled - (1 + e[1] * 2 / radius)) < 20 * abs(e[2]) * (2 / radius)**2
    value, slope = outgoing_solution(omega, ell, 6.0)
    mirror_value, mirror_slope = outgoing_solution(-np.conj(omega), ell, 6.0)
    assert abs(mirror_value - np.conj(value)) < 1e-10 * abs(value)
    assert abs(mirror_slope - np.conj(slope)) < 1e-10 * abs(slope)


def test_outgoing_solution_rejects_or_handles_extreme_frequencies():
    for omega in (0.0, -0.5j):
        with pytest.raises(ValueError, match="not available"):
            outgoing_solution(omega, 2, 6.0)
    value, slope = outgoing_solution(5.0 - 0.1j, 2, 6.0)          # used not to return
    assert np.isfinite(value) and np.isfinite(slope)
    with pytest.raises(OverflowError):
        outgoing_solution(QNM_FREQUENCIES[2][2], 2, 2000.0)       # R_up ~ exp(970)


def test_horizon_series_rejects_degenerate_frequency():
    with pytest.raises(ValueError, match="horizon series does not exist"):
        horizon_series(-0.75j, 2)


def test_overlap_checks_the_grid_and_the_data():
    r_grid, psi0, slope, v0 = chebyshev_test_data()
    omega = qnm_frequency(2, 0)
    reference = overlap(omega, 2, r_grid, psi0, slope, v0)
    # points at or inside the horizon
    wide = np.linspace(2.0, 20.0, 1801)
    with pytest.raises(ValueError, match="outside the horizon"):
        overlap(omega, 2, wide, 0 * wide, 0 * wide, 0 * wide)
    # a grid that stops inside the support
    half = r_grid <= 7.5
    with pytest.raises(ValueError, match="cover the support"):
        overlap(omega, 2, r_grid[half], psi0[half], slope[half], v0[half])
    # a grid that starts inside the support: also rejected, unless the data are
    # said to extend down to the first point
    upper = r_grid >= 7.5
    with pytest.raises(ValueError, match="inner edge"):
        overlap(omega, 2, r_grid[upper], psi0[upper], slope[upper], v0[upper])
    with pytest.raises(ValueError, match="inner edge"):
        excitation_coefficient(omega, 2, r_grid[upper], psi0[upper], slope[upper], v0[upper])
    partial = overlap(omega, 2, r_grid[upper], psi0[upper], slope[upper], v0[upper],
                      check_inner_edge=False)
    assert np.isfinite(partial) and abs(partial / reference - 1) > 1e-3
    # descending grid, wrong lengths, l < 2
    with pytest.raises(ValueError, match="ascending"):
        overlap(omega, 2, r_grid[::-1], psi0[::-1], slope[::-1], v0[::-1])
    with pytest.raises(ValueError, match="shape of r_grid"):
        overlap(omega, 2, r_grid, psi0[:1], slope, v0)
    with pytest.raises(ValueError, match="l >= 2"):
        overlap(omega, 1, r_grid, psi0, slope, v0)
    # without the derivative it is taken by finite differences
    assert abs(overlap(omega, 2, r_grid, psi0, None, v0) / reference - 1) < 1e-5
