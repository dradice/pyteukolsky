"""Tests for the Chebyshev x spin-weighted-harmonic initial data
(window_chebyshev_profile, mode_data, random_mode_data)."""

import numpy as np
import pytest

from pyteukolsky import (Grid, swsh, mode_data, random_mode_data,
                         window_chebyshev_profile)

R_INNER, R_OUTER = 3.0, 20.0
AZIMUTHAL = 2
ELLS = (2, 3, 4)


def spectral_grid():
    return Grid(1.9, 60.0, Nmu=12, Nr=200, order=4, angular="spectral", m=AZIMUTHAL)


def test_profile_vanishes_outside_support_and_is_window_times_series():
    radii = np.linspace(1.0, 30.0, 2001)
    coefficients = np.array([0.7, -0.3, 0.2, 0.05])
    profile, slope = window_chebyshev_profile(coefficients, radii, R_INNER, R_OUTER)
    outside = (radii <= R_INNER) | (radii >= R_OUTER)
    assert np.all(profile[outside] == 0.0) and np.all(slope[outside] == 0.0)
    # at the centre of the support the window is 1 and x = 0
    centre = 0.5 * (R_INNER + R_OUTER)
    value, _ = window_chebyshev_profile(coefficients, np.array([centre]), R_INNER, R_OUTER)
    assert np.isclose(value[0], np.polynomial.chebyshev.chebval(0.0, coefficients), rtol=1e-14)


def test_profile_derivative_matches_finite_difference():
    radii = np.linspace(R_INNER + 0.5, R_OUTER - 0.5, 301)
    coefficients = np.random.default_rng(1).standard_normal(10)
    step = 1e-5
    _, slope = window_chebyshev_profile(coefficients, radii, R_INNER, R_OUTER)
    above, _ = window_chebyshev_profile(coefficients, radii + step, R_INNER, R_OUTER)
    below, _ = window_chebyshev_profile(coefficients, radii - step, R_INNER, R_OUTER)
    centred_difference = (above - below) / (2 * step)
    assert np.max(np.abs(slope - centred_difference)) < 1e-7 * np.max(np.abs(slope))


def test_mode_data_projects_back_onto_each_ell():
    """2 pi sum_mu weight Y_l psi gives the radial profile of that l exactly."""
    grid = spectral_grid()
    generator = np.random.default_rng(2)
    psi_coefficients = generator.standard_normal((len(ELLS), 8))
    v_coefficients = generator.standard_normal((len(ELLS), 8))
    psi, v = mode_data(grid, ELLS, AZIMUTHAL, psi_coefficients, v_coefficients, R_INNER, R_OUTER)
    assert psi.shape == grid.shape and psi.dtype == np.complex128
    mu = grid.mu_interior
    for row, ell in enumerate(ELLS):
        projector = 2 * np.pi * grid.mu_weights * swsh(-2, ell, AZIMUTHAL, mu)
        for field, coefficients in ((psi, psi_coefficients), (v, v_coefficients)):
            projected = projector @ field
            expected, _ = window_chebyshev_profile(coefficients[row], grid.r, R_INNER, R_OUTER)
            assert np.max(np.abs(projected - expected)) < 1e-12 * np.max(np.abs(expected))


def test_mode_data_on_finite_difference_grid_interior():
    grid = Grid(1.9, 60.0, Nmu=16, Nr=100)
    psi, v = mode_data(grid, (2,), AZIMUTHAL, [[1.0, 0.5]], [[0.0, 1.0]], R_INNER, R_OUTER)
    rows = slice(grid.ghost_mu, grid.ghost_mu + grid.Nmu)
    assert np.all(np.isfinite(psi[rows])) and np.all(np.isfinite(v[rows]))
    assert np.max(np.abs(psi[rows])) > 0


def test_mode_data_rejects_wrong_number_of_rows():
    grid = spectral_grid()
    with pytest.raises(ValueError):
        mode_data(grid, ELLS, AZIMUTHAL, np.ones((2, 4)), np.ones((3, 4)), R_INNER, R_OUTER)


def test_random_mode_data_is_reproducible_and_rebuilt_from_coefficients():
    grid = spectral_grid()
    psi, v, coefficients = random_mode_data(grid, ELLS, AZIMUTHAL, n_radial=12,
                                            r_inner=R_INNER, r_outer=R_OUTER, seed=7)
    psi_again, v_again, _ = random_mode_data(grid, ELLS, AZIMUTHAL, n_radial=12,
                                             r_inner=R_INNER, r_outer=R_OUTER, seed=7)
    assert np.array_equal(psi, psi_again) and np.array_equal(v, v_again)
    assert coefficients["psi"].shape == (len(ELLS), 12)
    rebuilt_psi, rebuilt_v = mode_data(grid, coefficients["ells"], coefficients["m"],
                                       coefficients["psi"], coefficients["v"],
                                       coefficients["r_inner"], coefficients["r_outer"],
                                       coefficients["spin"])
    assert np.array_equal(psi, rebuilt_psi) and np.array_equal(v, rebuilt_v)


def test_random_mode_data_spectrum_and_ell_scale():
    """Coefficients fall off as exp(-k / decay) on average, and an l with scale 0 is absent."""
    grid = spectral_grid()
    n_radial, decay = 16, 3.0
    _, _, coefficients = random_mode_data(grid, ELLS, AZIMUTHAL, n_radial, R_INNER, R_OUTER,
                                          decay=decay, ell_amplitudes=[1.0, 0.0, 1.0], seed=3)
    assert np.all(coefficients["psi"][1] == 0.0) and np.all(coefficients["v"][1] == 0.0)
    # with the exp(-k / decay) factor divided out the draws are standard normal
    draws = np.concatenate([coefficients[key][[0, 2]] for key in ("psi", "v")])
    standardised = draws * np.exp(np.arange(n_radial) / decay)[None, :]
    assert 0.6 < np.std(standardised) < 1.4


def test_complex_coefficients_keep_their_imaginary_part():
    grid = spectral_grid()
    coefficients = np.array([[1.0 + 2.0j, -0.5j, 0.25]])
    psi, v = mode_data(grid, (3,), AZIMUTHAL, coefficients, 1j * coefficients, R_INNER, R_OUTER)
    projector = 2 * np.pi * grid.mu_weights * swsh(-2, 3, AZIMUTHAL, grid.mu_interior)
    expected, slope = window_chebyshev_profile(coefficients[0], grid.r, R_INNER, R_OUTER)
    assert np.iscomplexobj(expected) and np.iscomplexobj(slope)
    assert np.max(np.abs(expected.imag)) > 0
    assert np.max(np.abs(projector @ psi - expected)) < 1e-12 * np.max(np.abs(expected))
    assert np.max(np.abs(projector @ v - 1j * expected)) < 1e-12 * np.max(np.abs(expected))


def test_support_needs_inner_radius_below_outer_radius():
    for r_outer in (R_INNER, R_INNER - 1.0):
        with pytest.raises(ValueError, match="r_inner < r_outer"):
            window_chebyshev_profile([1.0], np.linspace(1.0, 30.0, 10), R_INNER, r_outer)


def test_spectral_grid_rejects_data_it_cannot_hold():
    """An l outside the grid's basis, or another m, would be stored as a
    different function, so mode_data refuses it."""
    grid = Grid(1.9, 60.0, Nmu=4, Nr=50, order=4, angular="spectral", m=AZIMUTHAL)   # l = 2..5
    with pytest.raises(ValueError, match="above the grid's angular basis"):
        mode_data(grid, (7,), AZIMUTHAL, [[1.0]], [[0.0]], R_INNER, R_OUTER)
    # an l below max(|m|, 2) is a different mistake: no Nmu would hold it
    grid_m3 = Grid(1.9, 60.0, Nmu=2, Nr=50, order=4, angular="spectral", m=3)        # l = 3, 4
    with pytest.raises(ValueError, match=r"below max\(\|m\|, \|spin\|\) = 3"):
        mode_data(grid_m3, (2, 3), 3, [[1.0], [1.0]], [[0.0], [0.0]], R_INNER, R_OUTER)
    with pytest.raises(ValueError, match="built for m"):
        mode_data(grid, (3,), 1, [[1.0]], [[0.0]], R_INNER, R_OUTER)
    mode_data(grid, (2, 5), AZIMUTHAL, [[1.0], [1.0]], [[0.0], [0.0]], R_INNER, R_OUTER)


def test_random_mode_data_checks_ell_amplitudes_and_scales_v():
    grid = spectral_grid()
    with pytest.raises(ValueError, match="ell_amplitudes"):
        random_mode_data(grid, ELLS, AZIMUTHAL, 4, R_INNER, R_OUTER, ell_amplitudes=[5.0])
    _, v, coefficients = random_mode_data(grid, ELLS, AZIMUTHAL, 6, R_INNER, R_OUTER,
                                          v_amplitude=0.0, seed=5)
    assert np.all(coefficients["v"] == 0.0) and np.all(v == 0.0)       # time-symmetric
    _, _, unit = random_mode_data(grid, ELLS, AZIMUTHAL, 6, R_INNER, R_OUTER, seed=5)
    _, _, tripled = random_mode_data(grid, ELLS, AZIMUTHAL, 6, R_INNER, R_OUTER,
                                     v_amplitude=3.0, seed=5)
    assert np.array_equal(tripled["psi"], unit["psi"])
    assert np.allclose(tripled["v"], 3.0 * unit["v"])


def test_random_initial_data_script_runs_and_repeats_from_its_output(tmp_path):
    """scripts/random_initial_data.py: a run saves the l-coefficients and the
    coefficients of its data, and --coefficients repeats the run exactly."""
    import importlib.util
    import os
    script = os.path.join(os.path.dirname(__file__), "..", "scripts", "random_initial_data.py")
    spec = importlib.util.spec_from_file_location("random_initial_data", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    settings = ["--rmax", "60", "--far_spacing", "1.0", "--t_final", "4", "--r_extract", "20",
                "--backend", "numpy"]
    first = module.main(["--ells", "2", "3", "--v_amplitude", "0", "--seed", "4",
                         "--stem", str(tmp_path / "first")] + settings)
    repeat = module.main(["--coefficients", first, "--stem", str(tmp_path / "repeat")] + settings)
    a, b = np.load(first), np.load(repeat)
    assert list(a["ells"]) == [2, 3] and a["psi_coefficients"].shape == (2, 12)
    assert np.all(a["v_coefficients"] == 0.0)
    for key in ("times", "mode_l2_r20", "mode_l3_r20", "psi_coefficients", "v_coefficients"):
        assert np.array_equal(a[key], b[key]), key
    assert a["mode_l2_r20"].shape == a["times"].shape and np.all(np.isfinite(a["mode_l2_r20"]))


def small_grid():
    return Grid(1.9, 60.0, Nmu=3, Nr=20, order=4, angular="spectral", m=AZIMUTHAL)   # l = 2..4


def test_covariance_fixes_the_layout_of_the_coefficients():
    """A rank-one covariance u u^T makes every draw a multiple of u, which pins
    down the flattening index = l_index * n_radial + k."""
    grid = small_grid()
    n_radial = 4
    direction = np.arange(1.0, len(ELLS) * n_radial + 1)           # 1..12
    _, _, coefficients = random_mode_data(grid, ELLS, AZIMUTHAL, n_radial, R_INNER, R_OUTER,
                                          covariance=np.outer(direction, direction),
                                          v_amplitude=0.5, seed=8)
    expected_shape = direction.reshape(len(ELLS), n_radial)
    for key in ("psi", "v"):
        ratio = coefficients[key] / expected_shape
        assert np.allclose(ratio, ratio[0, 0], rtol=1e-6, atol=0)
    # psi and v are independent draws in this layout
    assert not np.isclose(coefficients["psi"][0, 0], coefficients["v"][0, 0] / 0.5)


def test_joint_covariance_correlates_psi_and_v():
    """Joint (2N, 2N) covariance [[C, 2C], [2C, 4C]] forces v = 2 psi."""
    grid = small_grid()
    n_radial = 3
    n = len(ELLS) * n_radial
    factor = np.random.default_rng(0).standard_normal((n, n))
    block = factor @ factor.T
    joint = np.block([[block, 2 * block], [2 * block, 4 * block]])
    psi, v, coefficients = random_mode_data(grid, ELLS, AZIMUTHAL, n_radial, R_INNER, R_OUTER,
                                            covariance=joint, seed=9)
    scale = np.max(np.abs(coefficients["psi"]))
    assert np.max(np.abs(coefficients["v"] - 2 * coefficients["psi"])) < 1e-6 * scale
    rebuilt_psi, rebuilt_v = mode_data(grid, ELLS, AZIMUTHAL, coefficients["psi"],
                                       coefficients["v"], R_INNER, R_OUTER)
    assert np.array_equal(psi, rebuilt_psi) and np.array_equal(v, rebuilt_v)


def test_sample_covariance_matches_the_requested_one():
    grid = small_grid()
    requested = np.array([[2.0, 0.9], [0.9, 1.0]])
    draws = np.array([random_mode_data(grid, (2,), AZIMUTHAL, 2, R_INNER, R_OUTER,
                                       covariance=requested, seed=seed)[2]["psi"].ravel()
                      for seed in range(4000)])
    assert np.max(np.abs(np.cov(draws.T) - requested)) < 0.12
    assert np.max(np.abs(np.mean(draws, axis=0))) < 0.08


def test_covariance_is_validated():
    grid = small_grid()
    with pytest.raises(ValueError, match="covariance must have shape"):
        random_mode_data(grid, ELLS, AZIMUTHAL, 4, R_INNER, R_OUTER, covariance=np.eye(5))
    not_positive = np.array([[1.0, 2.0], [2.0, 1.0]])
    with pytest.raises(ValueError):
        random_mode_data(grid, (2,), AZIMUTHAL, 2, R_INNER, R_OUTER, covariance=not_positive)


def test_default_draws_are_unchanged_by_the_covariance_option():
    """Without covariance the seeded draws are those of the independent case."""
    grid = small_grid()
    _, _, coefficients = random_mode_data(grid, ELLS, AZIMUTHAL, 5, R_INNER, R_OUTER,
                                          decay=3.0, seed=21)
    generator = np.random.default_rng(21)
    spectrum = np.exp(-np.arange(5) / 3.0)[None, :]
    assert np.array_equal(coefficients["psi"], generator.standard_normal((3, 5)) * spectrum)
    assert np.array_equal(coefficients["v"], generator.standard_normal((3, 5)) * spectrum)


def test_options_that_a_covariance_overrides_are_refused():
    grid = small_grid()
    n = len(ELLS) * 3
    for option in (dict(decay=2.0), dict(ell_amplitudes=[1.0, 1.0, 1.0])):
        with pytest.raises(ValueError, match="cannot be combined"):
            random_mode_data(grid, ELLS, AZIMUTHAL, 3, R_INNER, R_OUTER, covariance=np.eye(n),
                             **option)
    with pytest.raises(ValueError, match="v_amplitude cannot be combined"):
        random_mode_data(grid, ELLS, AZIMUTHAL, 3, R_INNER, R_OUTER, covariance=np.eye(2 * n),
                         v_amplitude=0.5)
    # with an (N, N) covariance v_amplitude still applies
    _, _, half = random_mode_data(grid, ELLS, AZIMUTHAL, 3, R_INNER, R_OUTER, covariance=np.eye(n),
                                  v_amplitude=0.5, seed=2)
    _, _, unit = random_mode_data(grid, ELLS, AZIMUTHAL, 3, R_INNER, R_OUTER, covariance=np.eye(n),
                                  seed=2)
    assert np.allclose(half["v"], 0.5 * unit["v"])


def load_script():
    import importlib.util
    import os
    script = os.path.join(os.path.dirname(__file__), "..", "scripts", "random_initial_data.py")
    spec = importlib.util.spec_from_file_location("random_initial_data", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SHORT_RUN = ["--rmax", "60", "--far_spacing", "1.0", "--t_final", "2", "--r_extract", "20",
             "--backend", "numpy"]


def test_script_saves_the_cfl_it_used_and_how_the_data_were_drawn(tmp_path):
    module = load_script()
    saved = np.load(module.main(["--ells", "2", "3", "--cfl", "0.2", "--decay", "6",
                                 "--ell_amplitudes", "1", "2", "--v_amplitude", "0.5",
                                 "--seed", "9", "--n_radial", "5",
                                 "--stem", str(tmp_path / "run")] + SHORT_RUN))
    assert float(saved["cfl"]) == 0.2
    assert str(saved["data_from"]) == "random" and int(saved["seed"]) == 9
    assert int(saved["n_radial"]) == 5 and float(saved["decay"]) == 6.0
    assert list(saved["ell_amplitudes"]) == [1.0, 2.0] and float(saved["v_amplitude"]) == 0.5
    assert str(saved["covariance_file"]) == ""
    # defaults are saved as the values used
    default = np.load(module.main(["--ells", "2", "--stem", str(tmp_path / "default")] + SHORT_RUN))
    assert float(default["decay"]) == 4.0 and float(default["v_amplitude"]) == 1.0
    assert list(default["ell_amplitudes"]) == [1.0] and float(default["cfl"]) == 0.4
    # a joint covariance: decay, ell_amplitudes and v_amplitude do not apply
    np.save(tmp_path / "joint.npy", np.eye(2 * 5))
    joint = np.load(module.main(["--ells", "2", "--n_radial", "5", "--covariance",
                                 str(tmp_path / "joint.npy"), "--stem", str(tmp_path / "joint")]
                                + SHORT_RUN))
    assert np.isnan(joint["decay"]) and np.isnan(joint["v_amplitude"])
    assert str(joint["covariance_file"]).endswith("joint.npy")
    # a repeat records where its data came from
    repeat = np.load(module.main(["--coefficients", str(tmp_path / "run.npz"),
                                  "--stem", str(tmp_path / "repeat")] + SHORT_RUN))
    assert str(repeat["data_from"]).endswith("run.npz")


def test_script_refuses_options_it_would_ignore(tmp_path, capsys):
    module = load_script()
    run = module.main(["--ells", "2", "--stem", str(tmp_path / "run")] + SHORT_RUN)
    with pytest.raises(SystemExit):
        module.main(["--coefficients", run, "--seed", "3"] + SHORT_RUN)
    assert "would be ignored: --seed" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        module.main(["--r_inner", "1.5"] + SHORT_RUN)
    assert "2M < r_inner < r_outer" in capsys.readouterr().err
