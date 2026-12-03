"""The numba and cuda backends reproduce the numpy reference to round-off."""

import itertools
import numpy as np
import pytest

pytest.importorskip("numba")

from pyteukolsky import Grid, TeukolskyRHS, Evolution, gaussian_pulse


def _cuda_available():
    try:
        from numba import cuda
        return cuda.is_available()
    except Exception:
        return False


BACKENDS = ["numba", pytest.param("cuda", marks=pytest.mark.skipif(
    not _cuda_available(), reason="no CUDA device"))]


def _make_grid_and_rhs(order, angular, rmap, a, m, backend, *, one_sided,
                       dissipation, angular_filter):
    grid_options = dict(rmap=rmap, r_transition=15.0 if rmap == "loguniform" else None,
                        angular=angular, m=m if angular == "spectral" else None)
    grid = Grid(1.5, 120.0, Nmu=12, Nr=160, order=order, **grid_options)
    rhs = TeukolskyRHS(grid, 1.0, a, m, dissipation=dissipation,
                       one_sided_horizon=one_sided,
                       angular_filter=angular_filter if angular == "spectral" else 0.0,
                       backend=backend)
    return grid, rhs


def _random_state(grid, m, seed=0):
    rng = np.random.default_rng(seed)
    psi = gaussian_pulse(grid, r0=8.0, sigma_r=2.0, ell=2, m=m)
    psi += 0.3 * gaussian_pulse(grid, r0=15.0, sigma_r=3.0, ell=3, m=m) * (1 + 0.5j)
    psi += 1e-3 * (rng.standard_normal(grid.shape) + 1j * rng.standard_normal(grid.shape))
    v = 0.2j * psi + 1e-3 * rng.standard_normal(grid.shape)
    return psi, v


CASES = list(itertools.product(
    (2, 4), ("fd", "spectral"), ("log", "loguniform"), (True, False), (0.0, 0.1)))


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("order,angular,rmap,one_sided,dissipation", CASES)
def test_rhs_matches_numpy(order, angular, rmap, one_sided, dissipation, backend):
    m, a = 2, 0.7
    angular_filter = 0.5 if dissipation > 0 else 0.0
    settings = dict(one_sided=one_sided, dissipation=dissipation,
                    angular_filter=angular_filter)
    grid, reference_rhs = _make_grid_and_rhs(order, angular, rmap, a, m, "numpy", **settings)
    _, candidate_rhs = _make_grid_and_rhs(order, angular, rmap, a, m, backend, **settings)
    psi, v = _random_state(grid, m)
    expected_dpsi, expected_dv = reference_rhs.rhs(psi, v)
    actual_dpsi, actual_dv = candidate_rhs.rhs(psi, v)
    interior = grid.interior
    for expected, actual in ((expected_dpsi, actual_dpsi), (expected_dv, actual_dv)):
        scale = np.max(np.abs(expected[interior]))
        assert np.max(np.abs(expected[interior] - actual[interior])) <= 1e-12 * scale


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("angular,m", [("fd", 2), ("spectral", 2), ("spectral", -1)])
def test_evolution_matches_numpy(angular, m, backend):
    results = []
    for backend_name in ("numpy", backend):
        grid, rhs = _make_grid_and_rhs(4, angular, "loguniform", 0.6, m, backend_name,
                                       one_sided=True, dissipation=0.1, angular_filter=0.2)
        evo = Evolution(rhs)
        psi = gaussian_pulse(grid, r0=8.0, sigma_r=2.0, ell=2, m=m)
        evo.set_state(psi, np.zeros(grid.shape, dtype=complex))
        evo.add_detector(30.0, npoints=6)
        evo.evolve(20.0, cfl=0.4)
        results.append((evo.psi[grid.interior].copy(), evo.waveforms[30.0].copy(),
                        evo.times.copy()))
    (expected_psi, expected_waveform, expected_times), \
        (actual_psi, actual_waveform, actual_times) = results
    assert np.array_equal(expected_times, actual_times)
    assert np.max(np.abs(expected_psi - actual_psi)) <= 1e-11 * np.max(np.abs(expected_psi))
    assert (np.max(np.abs(expected_waveform - actual_waveform))
            <= 1e-11 * np.max(np.abs(expected_waveform)))


@pytest.mark.skipif(not _cuda_available(), reason="no CUDA device")
@pytest.mark.parametrize("angular", ["fd", "spectral"])
def test_cuda_advance_matches_numpy(angular):
    """Many RK4 steps on the GPU without copying the state back in between
    (Evolution.advance) agree with the numpy steps."""
    m = 2
    final_states = []
    for backend_name in ("numpy", "cuda"):
        grid, rhs = _make_grid_and_rhs(4, angular, "loguniform", 0.6, m, backend_name,
                                       one_sided=True, dissipation=0.1, angular_filter=0.2)
        evo = Evolution(rhs)
        evo.set_state(gaussian_pulse(grid, r0=8.0, sigma_r=2.0, ell=2, m=m),
                      np.zeros(grid.shape, dtype=complex))
        dt = evo.cfl_dt(0.4)
        evo.advance(150, dt)
        final_states.append(evo.psi[grid.interior].copy())
    expected_psi, actual_psi = final_states
    assert np.max(np.abs(expected_psi - actual_psi)) <= 1e-11 * np.max(np.abs(expected_psi))


@pytest.mark.parametrize("backend", BACKENDS)
def test_compiled_backend_rejects_narrow_ghost_width(backend):
    """The compiled kernels always fill and use two ghost columns at order 2."""
    grid = Grid(1.5, 120.0, Nmu=8, Nr=60, order=2, ghost=1)
    with pytest.raises(ValueError, match="ghost"):
        TeukolskyRHS(grid, 1.0, 0.0, 2, backend=backend)
    TeukolskyRHS(grid, 1.0, 0.0, 2, backend="numpy")   # still allowed


@pytest.mark.parametrize("backend", ["numpy"] + BACKENDS)
def test_advance_rejects_negative_step_count(backend):
    grid, rhs = _make_grid_and_rhs(4, "spectral", "loguniform", 0.0, 2, backend,
                                   one_sided=True, dissipation=0.0, angular_filter=0.0)
    evo = Evolution(rhs)
    with pytest.raises(ValueError, match="n_steps"):
        evo.advance(-1, 0.1)
    assert evo.t == 0.0


@pytest.mark.skipif(not _cuda_available(), reason="no CUDA device")
@pytest.mark.parametrize("record_every,snapshot_every", [(1, None), (7, None), (5, 3)])
def test_cuda_evolve_in_blocks_matches_single_steps(record_every, snapshot_every):
    """evolve() on CUDA takes the steps between two recordings in one block on
    the GPU. The waveforms, snapshots and final state must agree with a run
    that takes single steps (which passing on_step forces)."""
    m = 2
    results = []
    for on_step in (None, lambda: None):
        grid, rhs = _make_grid_and_rhs(4, "spectral", "loguniform", 0.6, m, "cuda",
                                       one_sided=True, dissipation=0.1, angular_filter=0.2)
        evo = Evolution(rhs)
        evo.set_state(gaussian_pulse(grid, r0=8.0, sigma_r=2.0, ell=2, m=m),
                      np.zeros(grid.shape, dtype=complex))
        evo.add_detector(30.0, npoints=6)
        dt = evo.cfl_dt(0.4)
        evo.evolve(40.5 * dt, dt=dt, record_every=record_every,
                   snapshot_every=snapshot_every, on_step=on_step)
        results.append((evo.times, evo.waveforms[30.0], evo.waveforms_v[30.0],
                        [psi for _, psi in evo.snapshots], evo.psi, evo.t))
    (times, waveform, waveform_v, snapshots, psi, t), (times_1, waveform_1, waveform_v_1,
                                                    snapshots_1, psi_1, t_1) = results
    assert np.allclose(times, times_1, rtol=0, atol=1e-12)
    assert abs(t - t_1) < 1e-12
    scale = np.max(np.abs(psi_1))
    assert np.max(np.abs(psi - psi_1)) <= 1e-12 * scale
    assert np.max(np.abs(waveform - waveform_1)) <= 1e-12 * scale
    assert np.max(np.abs(waveform_v - waveform_v_1)) <= 1e-12 * np.max(np.abs(waveform_v_1))
    assert len(snapshots) == len(snapshots_1)
    for snapshot, snapshot_1 in zip(snapshots, snapshots_1):
        assert np.max(np.abs(snapshot - snapshot_1)) <= 1e-12 * scale


@pytest.mark.parametrize("backend", ["numpy"] + BACKENDS)
def test_advance_records_dt_and_time_for_provenance(backend):
    grid, rhs = _make_grid_and_rhs(4, "spectral", "loguniform", 0.0, 2, backend,
                                   one_sided=True, dissipation=0.0, angular_filter=0.0)
    evo = Evolution(rhs)
    evo.set_state(gaussian_pulse(grid, r0=8.0, sigma_r=2.0, ell=2, m=2),
                  np.zeros(grid.shape, dtype=complex))
    dt = evo.cfl_dt(0.4)
    evo.advance(3, dt)
    record = evo.provenance()
    assert record["dt"] == dt
    assert record["t_final"] == pytest.approx(3 * dt)


@pytest.mark.parametrize("backend", ["numpy"] + BACKENDS)
@pytest.mark.parametrize("on_step", [None, lambda: None], ids=["blocks", "single_steps"])
def test_evolve_records_full_step_when_last_step_is_shorter(backend, on_step):
    """evolve() ending on a shorter last step still records the full dt and
    t_final (on CUDA, step() must not overwrite them). Passing on_step makes
    the CUDA run take single steps instead of blocks."""
    grid, rhs = _make_grid_and_rhs(4, "spectral", "loguniform", 0.0, 2, backend,
                                   one_sided=True, dissipation=0.0, angular_filter=0.0)
    evo = Evolution(rhs)
    evo.set_state(gaussian_pulse(grid, r0=8.0, sigma_r=2.0, ell=2, m=2),
                  np.zeros(grid.shape, dtype=complex))
    dt = evo.cfl_dt(0.4)
    evo.evolve(10.5 * dt, dt=dt, record_every=4, on_step=on_step)
    record = evo.provenance()
    assert record["dt"] == dt
    assert record["t_final"] == 10.5 * dt
    assert evo.t == pytest.approx(10.5 * dt)
    assert np.allclose(evo.times, [4 * dt, 8 * dt])


@pytest.mark.parametrize("backend", ["numpy"] + BACKENDS)
def test_step_leaves_recorded_dt_and_time_unchanged(backend):
    """step() records nothing: after advance(), a single step of another
    size leaves the dt and t_final given by provenance() as they were."""
    grid, rhs = _make_grid_and_rhs(4, "spectral", "loguniform", 0.0, 2, backend,
                                   one_sided=True, dissipation=0.0, angular_filter=0.0)
    evo = Evolution(rhs)
    evo.set_state(gaussian_pulse(grid, r0=8.0, sigma_r=2.0, ell=2, m=2),
                  np.zeros(grid.shape, dtype=complex))
    dt = evo.cfl_dt(0.4)
    evo.advance(3, dt)
    time_after_advance = evo.t
    evo.step(0.5 * dt)
    record = evo.provenance()
    assert record["dt"] == dt
    assert record["t_final"] == time_after_advance
    assert evo.t == pytest.approx(3.5 * dt)
