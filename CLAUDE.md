# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

PyTeukolsky is a pure-`numpy` finite-difference, time-domain solver for a single
azimuthal mode `psi_m(t, r, theta)` of the Teukolsky equation in ingoing
Kerr–Schild (horizon-penetrating) coordinates, following Campanelli et al.
(2001), gr-qc/0010034v2. The user supplies `(M, a)`, the azimuthal mode number
`m`, and initial data; the solver marches forward in time and records `psi_m` at
extraction radii for waveform analysis. It reproduces the Schwarzschild and Kerr
`l=m=2` fundamental QNM frequencies to ~1%.

`README.md` is the long-form reference (full formalism, the mode equation,
numerical method, validation tables). Consult it for physics/math detail; this
file is the orientation map.

## Commands

Plain `python`/`python3` are **not** on PATH. Always use the user's interpreter,
which has numpy/scipy/sympy/matplotlib/pytest/numba. This machine has an
NVIDIA GPU (RTX 2000 Ada), so the 46 CUDA tests run too; without a GPU they
are skipped:

```bash
~/local/miniforge/bin/python scripts/check_equations.py   # symbolic verification — CHECK 1-2 "IDENTICAL", CHECK 3-7 "OK"
~/local/miniforge/bin/python scripts/run_example.py       # end-to-end demo (writes gitignored *.gif/*.npz/*.png)
~/local/miniforge/bin/python -m pytest                    # full suite
~/local/miniforge/bin/python -m pytest tests/test_kerr.py::test_name   # one test
```

`scripts/check_equations.py` is the **source of truth for every equation**. When
you change any coefficient or operator in the solver, update the corresponding
`def` there and re-run it; CHECK 1 and 2 must report `IDENTICAL -> difference
simplifies to 0`, and CHECK 3-7 must report `OK`.

## Architecture

The solver is a three-layer stack, each owning the one below; the public API is
re-exported from `pyteukolsky/__init__.py`.

1. **`Grid` (`grid.py`)** — coordinates, FD operators, ghost fills. No physics.
2. **`TeukolskyRHS` (`equation.py`)** — precomputes the PDE coefficient arrays
   from `(M, a, m)` and exposes `rhs(psi, v)`. Owns a `Grid`.
3. **`Evolution` (`evolve.py`)** — RK4 method-of-lines time driver, CFL timestep,
   detectors, snapshot/waveform I/O. Owns a `TeukolskyRHS`.

Plus three leaf modules: `initialdata.py` (`swsh`, `gaussian_pulse`, and the
Chebyshev x `_{-2}Y_lm` data `mode_data`, `random_mode_data`),
`diagnostics.py` (`project_swsh`, `fit_qnm_frequency`) and `excitation.py`
(`excitation_coefficient`: QNM amplitudes of initial data from the radial Green's
function, a = 0; derivation in `docs/qnm_excitation.tex`, equations in CHECK 7).

### Key design decisions (the non-obvious parts)

- **First-order-in-time reduction.** The state is the pair `(psi, v)` with
  `v = d_t psi`. This turns the mixed `psi_tr` term into an explicit spatial
  derivative `v_r`, so the whole system is method-of-lines + RK4. `d_t psi = v`,
  `d_t v = invA * (L[psi] + B*v_r + Cv*v)` where
  `L[psi] = Delta*psi_rr + Cr*psi_r + angular(psi) - V*psi`.

- **The field is complex everywhere.** `Cv = 4r + 4i*a*mu + 6M` and
  `Cr = 2i*a*m + 6r - 6M` have imaginary parts, so all field/coefficient arrays
  are `complex128` even for `a=0`. The full Kerr `a`-dependence already lives in
  the coefficients (`Sigma = r^2 + a^2*mu^2`, `Delta`, `A`, `Cv`, `Cr`); there is
  **no separate Kerr code path** — a 2D `(r, mu)` run captures the spheroidal
  angular structure automatically. For `a!=0` use the complex branch of
  `fit_qnm_frequency` (it auto-detects real vs. complex input).

- **Logarithmic radial grid.** Uniform in `x` with `r = M*exp(x)`, so
  `drdx = d2rdx2 = r` and the chain rule for `dr`/`drr` is trivial. Fine near the
  horizon, coarse far away. `dr_cell = r*dx` is the physical cell width used by
  CFL.

- **Log-uniform radial map (opt-in, `Grid(rmap="loguniform", r_transition=r_t)`).**
  `x = ln(r/M) + r/r_t`: log spacing (`~r*dx`) for `r << r_t`, uniform spacing
  `r_t*dx` beyond, so outgoing waves keep a fixed number of points per
  wavelength out to large extraction radii. `r(x)` is inverted by Newton
  (`_r_of_x_loguniform`); `drdx = r r_t/(r+r_t)`,
  `d2rdx2 = drdx r_t^2/(r+r_t)^2`. All radial stencils already take general
  `drdx`/`d2rdx2`, so nothing else changes. Use `Grid.x_of_r`/`r_of_x`.

- **Spectral angular grid (opt-in, `Grid(angular="spectral", m=m)`).** Nodes
  are Gauss-Jacobi points for the weight `(1-mu)^|m-2| (1+mu)^|m+2|`, the
  pole behaviour of `_{-2}Y_lm`; the basis is `_{-2}Y_lm`,
  `l = max(|m|,2) ..`, built from Jacobi polynomials. `TeukolskyRHS` applies
  the whole angular part (`angular - V`) as one matrix with eigenvalue
  `-(l-2)(l+3)`. `Grid.mu_weights` integrates products of basis functions
  exactly: pass it to `project_swsh(..., weights=)` and the l-projections
  are exact (no Gram-matrix correction). There are no angular ghost rows:
  `ghost_mu = 0`, so slice mu with `ghost_mu` or use `Grid.mu_interior`,
  never `ghost`. KO dissipation in mu is off; `angular_filter=` gives an
  optional high-l modal damping instead. At `a = 0` the l modes do not
  couple and the angular discretization is exact; for `a != 0` choose
  `Nmu` a few beyond the highest l that matters.

- **Detectors.** `add_detector(r)` interpolates linearly in r (2nd order,
  errors ~1e-3 at 0.5M spacing). `add_detector(r, npoints=6)` uses Lagrange
  weights in x; use it with `order=4`. Every detector is stored as
  `(r_extract, radial_indices, weights)`.

- **Projection normalisation.** `swsh` is normalised over the sphere,
  `2 pi * int Y^2 dmu = 1`, and `project_swsh` integrates over mu only, so for
  `psi = f(r) * swsh(-2, l, m, mu)` it returns `f / (2 pi)`. Multiply by `2 pi`
  to get the l-coefficient `f` itself (the same holds for
  `sum(mu_weights * Y * psi)` on the spectral grid).

- **`swsh`** evaluates `_{-2}Y_lm` through the Jacobi polynomial
  (`jacobi_polynomial`, three-term recurrence), the same function that builds
  the spectral basis. It reproduces the earlier Wigner-d sum to round-off
  (signs included) and stays accurate at high l, where that sum lost digits
  and overflowed. Relation to waveformtools:
  `swsh(-2, l, m, mu) = (-1)^m Re Yslm_vec(-2, l, m, arccos(mu), 0)`.

- **Backends (`TeukolskyRHS(..., backend=)`).** `"numpy"` is the reference.
  `"numba"` is a fused single-core kernel (`_numba_rhs.py`); `"cuda"`
  (`_cuda_rhs.py`, numba.cuda) runs on an NVIDIA GPU. Both match numpy to
  round-off (`tests/test_numba_backend.py`). For many steps between outputs
  use `Evolution.advance(n_steps, dt)`: on CUDA it copies the state to the
  GPU once and back once, while `step()` copies every step. `evolve()` does
  this itself between recordings/snapshots unless `on_step` is given. Only
  `advance()` and `evolve()` record `dt`/`t_final` for `provenance()`;
  `step()` and the private `_advance_on_gpu()` record nothing. The compiled
  backends need ghost width >= 2 (order 2) or 3 (order 4) and raise
  otherwise. Timing on the 4489 x 16 grid (order 4, spectral): numpy 176 ms,
  numba 15.8 ms, CUDA (GTX 1650 Ti) 1.84 ms per RK4 step.

- **Angular variable is `mu = cos(theta)`, staggered** (default `angular="fd"`). Cells at
  `mu_j = -1 + (j-1/2)*dmu` so no point lands exactly on a pole. The angular
  operator is the Legendre operator `d/dmu[(1-mu^2) d/dmu]` (flux form, faces at
  `mu_j + dmu/2`) and the potential is rational: `V = (2mu - m)^2/(1-mu^2) - 2`.
  No trig anywhere. Verified by CHECK 3.

- **Ghost cells (width 2 each side for `order=2`, 3 for `order=4`; no angular
  ghosts on the spectral grid).** Radial inner/outer use polynomial
  extrapolation (`fill_ghosts_r`); the FD angular grid uses pole reflection with sign
  `parity = (-1)**m` (`fill_ghosts_mu`). The parity sign is physically required —
  forcing the wrong sign shifts the recovered QNM frequency measurably.

- **Sommerfeld outgoing BC is applied inside `TeukolskyRHS.rhs`**, not in the
  ghost fill: at the outermost interior cell it overrides `d_t psi = -d_r psi -
  psi/r` (same for `v`).

- **One-sided excision stencil at the horizon (`one_sided_horizon=True`).**
  `Grid.dr_onesided`/`Grid.drr_onesided` compute the same 2nd-order one-sided
  formula already used for the array-edge padding in `dr`/`drr`, but at an
  arbitrary column. `TeukolskyRHS` locates `self.i_exc`, the first interior
  column with `r > r_+` (from the sign of `Delta`, robust against `rmin` below
  `r_-` for Kerr), and — when the flag is set — overrides `psi_r`/`psi_rr`/
  `v_r` at that column so the exterior domain never reads a ghost or
  inside-horizon value. Because `dr`/`drr` are 3-point stencils this
  single-column override is provably sufficient. Kreiss-Oliger dissipation has
  a wider (±2) reach, so `ko_dissipation_r`'s contribution is also masked at
  `i_exc:i_exc+2` when the flag is set — easy to miss, since without it the
  dissipation term alone reintroduces the leak it's meant to prevent.

### Equation hierarchy

Three nested forms, all defined and cross-checked in `check_equations.py`:

- **BIG** — full Teukolsky equation for `psi_4`.
- **PTC** — the 3D equation actually evolved, for `psi = zeta^4 * psi_4` with
  `zeta = r - i a cos(theta)`. (`PTC = 2*Sigma*zeta^4 * BIG`.)
- **MODE** — the per-`m` 2D reduction `psi = sum_m psi_m exp(i m phi)`; this is
  what the solver integrates.

CHECK 1: MODE is the exact reduction of PTC. CHECK 2: PTC descends from BIG.
CHECK 3: the angular sector reduces to the rational-in-`mu` Legendre form.
CHECK 4: `psi_4` from `psi_m` (`psi4_kinnersley`) peels as `1/r`. CHECK 5: the
angular operator has eigenvalue `-(l-2)(l+3)` on `_{-2}Y_lm` (spectral grid).
CHECK 6: the log-uniform map's `drdx`, `d2rdx2` and the `drr` chain rule.
CHECK 7: the a = 0 coefficients of `excitation.py` derived from MODE, the
Laplace-transformed equation, its source and weight, and the horizon series.

## Working with QNM runs (gotcha)

Set `rmin` just **inside** the horizon `r_+ = M + sqrt(M^2 - a^2)` (e.g.
`rmin = 1.99` for Schwarzschild `r_+ = 2M`, or `0.99*r_+` for Kerr) so every
interior cell sits **outside** `r_+`. Interior cells inside the horizon land where
`Cv/A` is positive-real, producing slow exponential growth that leaks through the
centered-difference stencil. Fit the ringdown after the initial burst and before
the first Sommerfeld reflection from `rmax` (for the standard demo: window
`[90, 130]M`).

This `rmin` tuning is a workaround, not a fix — `TeukolskyRHS(...,
one_sided_horizon=True)` is the real fix: it excises the inside-horizon
columns from ever being read by the exterior domain (see the "One-sided
excision stencil" bullet above), so the correct QNM frequency is recovered
even from an aggressively-placed `rmin` that puts several interior columns
inside the horizon (see `tests/test_validation.py::
test_schwarz_qnm_frequency_aggressive_rmin_one_sided` and
`scripts/stability_excision_test.py`). It defaults to `False`
(`TeukolskyRHS`/`Grid` API) to stay opt-in; `run_example.py`/`single_mode.py`
enable it by default.

## Repository notes

- **Never commit `ks6.tex`** (the source paper). It was downloaded from arXiv,
  we have no redistribution rights, and it is gitignored. If present it is local
  only.
- `scripts/run_example.py` outputs (`*.gif`, `*.npz`, `*_static.png`) are
  gitignored.
