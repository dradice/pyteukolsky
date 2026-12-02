"""The numba and cuda backends reproduce the numpy reference to round-off."""

import itertools
import numpy as np
import pytest

pytest.importorskip("numba")

from pyteukolsky import Grid, TeukolskyRHS, Evolution, gaussian_pulse


def _cuda_ok():
    try:
        from numba import cuda
        return cuda.is_available()
    except Exception:
        return False


BACKENDS = ["numba", pytest.param("cuda", marks=pytest.mark.skipif(
    not _cuda_ok(), reason="no CUDA device"))]


def _make(order, angular, rmap, a, m, one_sided, eps, filt, backend):
    kw = dict(rmap=rmap, r_transition=15.0 if rmap == "loguniform" else None,
              angular=angular, m=m if angular == "spectral" else None)
    g = Grid(1.5, 120.0, Nmu=12, Nr=160, order=order, **kw)
    rhs = TeukolskyRHS(g, 1.0, a, m, dissipation=eps, one_sided_horizon=one_sided,
                       angular_filter=filt if angular == "spectral" else 0.0,
                       backend=backend)
    return g, rhs


def _state(g, m, seed=0):
    rng = np.random.default_rng(seed)
    psi = gaussian_pulse(g, r0=8.0, sigma_r=2.0, ell=2, m=m)
    psi += 0.3 * gaussian_pulse(g, r0=15.0, sigma_r=3.0, ell=3, m=m) * (1 + 0.5j)
    psi += 1e-3 * (rng.standard_normal(g.shape) + 1j * rng.standard_normal(g.shape))
    v = 0.2j * psi + 1e-3 * rng.standard_normal(g.shape)
    return psi, v


CASES = list(itertools.product(
    (2, 4), ("fd", "spectral"), ("log", "loguniform"), (True, False), (0.0, 0.1)))


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("order,angular,rmap,one_sided,eps", CASES)
def test_rhs_matches_numpy(order, angular, rmap, one_sided, eps, backend):
    m, a = 2, 0.7
    filt = 0.5 if eps > 0 else 0.0
    g, r_np = _make(order, angular, rmap, a, m, one_sided, eps, filt, "numpy")
    _, r_nb = _make(order, angular, rmap, a, m, one_sided, eps, filt, backend)
    psi, v = _state(g, m)
    a1, b1 = r_np.rhs(psi, v)
    a2, b2 = r_nb.rhs(psi, v)
    I = g.interior
    for x, y in ((a1, a2), (b1, b2)):
        scale = np.max(np.abs(x[I]))
        assert np.max(np.abs(x[I] - y[I])) <= 1e-12 * scale


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("angular,m", [("fd", 2), ("spectral", 2), ("spectral", -1)])
def test_evolution_matches_numpy(angular, m, backend):
    out = []
    for backend in ("numpy", backend):
        g, rhs = _make(4, angular, "loguniform", 0.6, m, True, 0.1, 0.2, backend)
        evo = Evolution(rhs)
        psi = gaussian_pulse(g, r0=8.0, sigma_r=2.0, ell=2, m=m)
        evo.set_state(psi, np.zeros(g.shape, dtype=complex))
        evo.add_detector(30.0, npoints=6)
        evo.evolve(20.0, cfl=0.4)
        out.append((evo.psi[g.interior].copy(), evo.waveforms[30.0].copy(), evo.times.copy()))
    (p1, w1, t1), (p2, w2, t2) = out
    assert np.array_equal(t1, t2)
    assert np.max(np.abs(p1 - p2)) <= 1e-11 * np.max(np.abs(p1))
    assert np.max(np.abs(w1 - w2)) <= 1e-11 * np.max(np.abs(w1))


@pytest.mark.skipif(not _cuda_ok(), reason="no CUDA device")
@pytest.mark.parametrize("angular", ["fd", "spectral"])
def test_cuda_advance_matches_numpy(angular):
    """Many steps on the device between host copies (Evolution.advance)."""
    m = 2
    res = []
    for backend in ("numpy", "cuda"):
        g, rhs = _make(4, angular, "loguniform", 0.6, m, True, 0.1, 0.2, backend)
        evo = Evolution(rhs)
        evo.set_state(gaussian_pulse(g, r0=8.0, sigma_r=2.0, ell=2, m=m),
                      np.zeros(g.shape, dtype=complex))
        dt = evo.cfl_dt(0.4)
        evo.advance(150, dt)
        res.append(evo.psi[g.interior].copy())
    assert np.max(np.abs(res[0] - res[1])) <= 1e-11 * np.max(np.abs(res[0]))
