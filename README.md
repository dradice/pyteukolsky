# PyTeukolsky: Teukolsky equation in Kerr–Schild coordinates

PyTeukolsky is a `numpy`-based, finite-difference, time-domain solver for a
single azimuthal mode $\psi_m(t,r,\theta)$ of the Teukolsky equation in
ingoing Kerr–Schild (horizon-penetrating) coordinates, following the approach
of [Campanelli et al. (2001)](https://arxiv.org/abs/gr-qc/0010034v2).

The user supplies the black-hole parameters $(M, a)$, the azimuthal mode number
$m$, and initial data for $\psi_m$; the solver marches forward in time and
records $\psi_m$ at chosen extraction radii for waveform analysis. It reproduces
the Schwarzschild and Kerr $\ell=m=2$ fundamental quasi-normal-mode (QNM)
frequencies to ~1% (see [Validation](#validation)).

## Formalism

The Teukolsky equation is decomposed into azimuthal modes,
$\psi=\sum_m \psi_{m} e^{im{\tilde\varphi}}$. Each mode evolves according to

```math
\begin{align*}
(\Sigma + 2Mr){{\partial^2 {\psi_m}}\over
{\partial t^2}} -&\Delta {{\partial^2 {\psi_m}}\over
{\partial r^2}} - (2\, a\, i\, m + 6\, r - 6\, M){{\partial {\psi_m}}\over
{\partial r}} \\
&-{{1}\over {\sin \theta}}{{\partial}\over {\partial \theta}} \left (
\sin \theta {{\partial {\psi_m}}\over {\partial \theta}}\right )
-4\, M\, r{{\partial^2 {\psi_m}}\over {\partial t\, \partial r}} \\
& - \left ({4\, r+4\, i\, a\, \cos\theta+6\, M}\right ) {{\partial {\psi_m}}\over {\partial
 t}} \\
&+ (4\cot^{2}\theta-2+{m^2}\csc^{2}\theta-4\, m\, \cot\theta\csc\theta){\psi_m}
= 0.
\end{align*}
```

Here $(t,r,\theta,\varphi)$ are the Kerr–Schild coordinates,

```math
\Sigma = r^2 + a^2\, \cos^2\theta, \qquad
\Delta = r^2 - 2\, M\, r + a^2,
```

and $(M,a)$ are the mass and Kerr spin parameter of the black hole. The field
$\psi_m$ is **complex** everywhere — the coefficients contain $i\,a\,m$ and
$i\,a\cos\theta$ — so all field and coefficient arrays are `complex128`.

The script `scripts/check_equations.py` symbolically verifies the equations. It
checks (CHECK 1) that the mode equation above is the exact $e^{im\varphi}$
reduction of the 3D equation the code evolves, (CHECK 2) that the latter
descends from the full $\psi_4$ Teukolsky equation, and (CHECK 3) that the
angular operator and potential reduce to the rational-in-$\mu$ forms used in the
code (below). CHECK 4 checks the $1/r$ fall-off of $\psi_4$ extracted from
$\psi_m$; CHECK 5 that the angular operator has eigenvalue $-(\ell-2)(\ell+3)$
on $_{-2}Y_{\ell m}$ (used by the spectral angular grid); CHECK 6 the
derivatives of the log-uniform radial map; CHECK 7 that the $a=0$ coefficients
used by `excitation.py` are those of the mode equation, and the
Laplace-transformed radial equation, its source, Sturm–Liouville weight and
horizon series built from them. **Treat this script as the source of truth for
every coefficient.**

## Installation & requirements

```bash
git clone https://github.com/dradice/PyTeukolsky
cd PyTeukolsky
pip install -e .
```

Core dependencies (`numpy`, `scipy`) are installed automatically.
Optional extras:

```bash
pip install "pyteukolsky[plot]"   # matplotlib — for scripts/run_example.py
pip install "pyteukolsky[sympy]"  # sympy>=1.18 — for scripts/check_equations.py
pip install "pyteukolsky[dev]"    # pytest — to run the test suite
pip install "pyteukolsky[numba]"  # numba — for backend="numba" and backend="cuda"
pip install "pyteukolsky[qnm]"    # qnm — QNM frequencies beyond the built-in table (excitation.py)
```

`backend="cuda"` also needs an NVIDIA GPU with a working driver and CUDA
toolkit for `numba.cuda` (see [Backends](#backends)).

Then import the package:

```python
from pyteukolsky import Grid, TeukolskyRHS, Evolution
from pyteukolsky import swsh, gaussian_pulse, project_swsh, fit_qnm_frequency
```

## Quick start

A Schwarzschild ($a=0$) $\ell=m=2$ ringdown:

```python
from pyteukolsky import Grid, TeukolskyRHS, Evolution
from pyteukolsky import swsh, gaussian_pulse, project_swsh, fit_qnm_frequency

M, a, m = 1.0, 0.0, 2
# rmin just inside r_+ = 2M to keep all interior cells outside the horizon
grid = Grid(rmin=1.99, rmax=100.0, Nmu=32, Nr=200, M=M)
rhs  = TeukolskyRHS(grid, M, a, m, dissipation=0.1)
sim  = Evolution(rhs)

# Time-symmetric Gaussian pulse: pass it as both slices so v = 0 exactly
psi0 = gaussian_pulse(grid, r0=10.0, sigma_r=2.0, ell=2, m=m)
sim.set_initial_data(psi0=psi0, psi1=psi0, dt_init=1e-3)

sim.add_detector(30.0)
sim.evolve(t_final=140.0, cfl=0.45)

# Project the detector mu-profile onto _{-2}Y_{2m}, then fit the ringdown
mu = grid.mu_interior
psi_22 = project_swsh(sim.waveforms[30.0], mu, swsh(-2, 2, m, mu),
                      weights=grid.mu_weights)
omega_R, omega_I = fit_qnm_frequency(sim.times, psi_22.real,
                                     t_start=90.0, t_end=130.0)
print(f"Mω = {M*omega_R:.4f} + {M*omega_I:.4f}i")
# Schwarzschild ℓ=m=2: Mω ≈ 0.3737 - 0.0890i
```

**Timing note ($a=0$).** The outgoing burst from $r_0=10\,M$ peaks at
$r_{\rm ext}=30\,M$ around $t\approx60\text{–}80\,M$. Fit *after* the burst
($t\gtrsim90\,M$) and *before* the first Sommerfeld reflection from
$r_{\rm max}=100\,M$ ($t\approx160\,M$).

**Choosing `rmin`.** With the logarithmic grid, choose $r_{\rm min}$ just inside
the horizon $r_+=M+\sqrt{M^2-a^2}$ ($r_+=2M$ for Schwarzschild) so that *every
interior cell* sits outside $r_+$. Placing interior cells inside the horizon
(e.g. $r_{\rm min}=1.5\,M$) lands them where the $C_v/A$ coefficient is
positive-real, producing slow exponential growth that leaks through the
centered-difference stencil. Passing `one_sided_horizon=True` to
`TeukolskyRHS` removes this restriction (see
[Boundary conditions](#boundary-conditions)).

**Same run, higher accuracy.** The opt-in options below give 4th-order radial
differences, a log-uniform radial map, a spectral angular grid, 6-point
detector interpolation and a compiled backend:

```python
grid = Grid(rmin=1.9, rmax=300.0, Nmu=8, Nr=500, M=M, order=4,
            rmap="loguniform", r_transition=20.0, angular="spectral", m=m)
rhs  = TeukolskyRHS(grid, M, a, m, dissipation=0.1, one_sided_horizon=True,
                    backend="numba")          # or "numpy" (default) or "cuda"
sim  = Evolution(rhs)
sim.set_state(gaussian_pulse(grid, r0=10.0, sigma_r=2.0, ell=2, m=m), 0.0)
sim.add_detector(30.0, npoints=6)
sim.evolve(t_final=130.0, cfl=0.4)
```

The projection and fit are the same as above; `grid.mu_weights` makes the
projection exact on the spectral grid.

## Running the code

```bash
# Symbolic equation check (source of truth): CHECK 1-2 report "IDENTICAL",
# CHECK 3-7 report "OK"
python scripts/check_equations.py

# End-to-end demo: ringdown of a Gaussian pulse, with figures and animations
python scripts/run_example.py

# Random Chebyshev x harmonic initial data: evolve, save the waveform of each l
python scripts/random_initial_data.py

# QNM content of that run predicted from its initial data, compared with the waveform
python scripts/qnm_excitation.py random_data.npz

# Test suite (298 tests; the 92 in test_numba_backend.py need numba, and 46
# of those also need a CUDA GPU; tests without them are skipped)
pytest
```

`scripts/run_example.py` evolves a time-symmetric 2D Gaussian pulse on the log-$r$
grid and writes a static figure, 1D and 2D GIF animations, and a waveform
`.npz`. It plots $r\,\mathrm{Re}[\psi_m]$ (not $\psi_m$) to remove the $1/r$
fall-off. All of its outputs (`*.gif`, `*.npz`, `*_static.png`) are gitignored.

`scripts/random_initial_data.py` draws random initial data with
`random_mode_data` (Chebyshev polynomials in $r$ under a smooth window, times
${}_{-2}Y_{\ell m}$ for each $\ell$), evolves them on Schwarzschild with the
log-uniform map and the spectral angular grid, and writes `<stem>.npz` with the
$\ell$-coefficient of $\psi$ at each extraction radius (`mode_l<l>_r<radius>`),
the coefficients of the data, so that a run can be repeated exactly, and how they
were drawn (seed, `decay`, amplitudes, covariance file):

```bash
# l = 2, 3, 4 from seed 1; a few seconds with numba
python scripts/random_initial_data.py

# time-symmetric l = 2 data (v = 0), another seed
python scripts/random_initial_data.py --ells 2 --v_amplitude 0 --seed 11 --stem l2_symmetric

# rougher data closer to the hole, l = 4 twice as strong
python scripts/random_initial_data.py --r_inner 2.5 --r_outer 12 --n_radial 16 \
    --decay 8 --ell_amplitudes 1 1 2 --stem rough

# coefficients from a multivariate Gaussian with your covariance (saved with np.save)
python scripts/random_initial_data.py --ells 2 3 --n_radial 8 \
    --covariance my_covariance.npy --stem correlated

# repeat a saved run exactly, on a finer grid and on the GPU
python scripts/random_initial_data.py --coefficients random_data.npz \
    --far_spacing 0.25 --backend cuda --stem random_data_fine
```

The same in Python:

```python
from pyteukolsky import Grid, TeukolskyRHS, Evolution, mode_data, random_mode_data

grid = Grid(1.997, 300.0, Nmu=3, Nr=796, order=4, rmap="loguniform",
            r_transition=20.0, angular="spectral", m=2)          # holds l = 2, 3, 4

# random coefficients; `coefficients` is all that is needed to rebuild the data
psi, v, coefficients = random_mode_data(grid, ells=(2, 3, 4), m=2, n_radial=12,
                                        r_inner=3.0, r_outer=20.0, seed=1)

# correlated coefficients: any covariance matrix over the (l, k) coefficients
import numpy as np
k = np.arange(12)
smooth = np.exp(-0.5 * (k[:, None] - k[None, :])**2 / 2.0**2) * np.exp(-(k[:, None] + k[None, :]) / 4.0)
covariance = np.kron(np.eye(3), smooth)            # the same for each l, no l-l correlation
psi, v, coefficients = random_mode_data(grid, (2, 3, 4), 2, n_radial=12, r_inner=3.0,
                                        r_outer=20.0, covariance=covariance, seed=1)

# or coefficients of your choice: one row per l, one column per Chebyshev term
psi, v = mode_data(grid, ells=(2,), m=2,
                   psi_coefficients=[[1.0, 0.0, -0.5]],
                   v_coefficients=[[0.0, 0.0, 0.0]],              # time-symmetric
                   r_inner=3.0, r_outer=20.0)

evo = Evolution(TeukolskyRHS(grid, 1.0, 0.0, 2, dissipation=0.1, one_sided_horizon=True))
evo.set_state(psi, v)
evo.add_detector(30.0, npoints=6)
evo.evolve(150.0, cfl=0.4)
```

`scripts/qnm_excitation.py` takes the `.npz` of such a run and, from the
coefficients of the initial data alone, computes the excitation coefficient
$C_n$ of each quasinormal mode (see "QNM excitation coefficients" below). It
prints $\omega_n$, $|C_n|$ and $\arg C_n$ for each $\ell$, then compares the
predicted $n=0$ amplitude at each extraction radius with a fit to the evolved
waveform:

```bash
python scripts/random_initial_data.py --t_final 200
python scripts/qnm_excitation.py random_data.npz
#   l=2 n=0  omega = 0.373672 -0.088962i   |C_n| = 3.260503e+04   arg C_n = +2.6426
#   ...
#   r = 30 M  l=2  t = 90 M  predicted = 1.462318e+01  fitted = 1.462568e+01  relative difference = 2.1e-04

# fundamental and first overtone only, later fit start
python scripts/qnm_excitation.py random_data.npz --n_overtones 2 --fit_start 130
```

The same in Python, with the coefficients returned by `random_mode_data`:

```python
from pyteukolsky import mode_data_excitation, ringdown_signal, qnm_frequency

psi, v, c = random_mode_data(grid, (2, 3, 4), 2, n_radial=12, r_inner=3.0, r_outer=20.0, seed=1)
result = mode_data_excitation(c["ells"], c["psi"], c["v"], c["r_inner"], c["r_outer"],
                              n_overtones=3)
result["frequencies"][0, 0]       # omega of l = 2, n = 0 (also qnm_frequency(2, 0))
result["coefficients"][0, 0]      # its excitation coefficient C_0

# predicted QNM part of the l = 2 coefficient of psi at r = 30 M (outside the data),
# and of r psi at infinity against retarded_times = t - r - 4 ln(r/2)
at_30 = ringdown_signal(times, 2, result["frequencies"][0], result["coefficients"][0],
                        result["mirror_coefficients"][0], radius=30.0, r_outer=c["r_outer"])
at_infinity = ringdown_signal(retarded_times, 2, result["frequencies"][0],
                              result["coefficients"][0], result["mirror_coefficients"][0])
```

## Numerical method

### Method of lines (first-order-in-time reduction)

The mode equation contains a *mixed* derivative $\psi_{tr}$, which in a
second-order-in-time update would couple the new time level across radial
neighbours and make the scheme implicit. The code reduces to first order in
time instead: introduce the velocity $v\equiv\partial_t\psi$, so $\psi_{tr}=
\partial_r v$ becomes an ordinary *spatial* derivative of a known field and the
update stays fully explicit. Solving the mode equation for the highest time
derivative gives the evolution system

```math
\begin{aligned}
\partial_t \psi &= v,\\[4pt]
\partial_t v &= \frac{1}{A}\Big[\, \mathcal{L}[\psi] \;+\; 4Mr\,\partial_r v \;+\; C_v\, v \,\Big],
\end{aligned}
```

with the angular variable $\mu\equiv\cos\theta$,

```math
\begin{aligned}
A      &= \Sigma + 2Mr,\qquad \Sigma = r^2 + a^2\mu^2,\qquad C_v = 4r + 4\,i\,a\,\mu + 6M,\\
\mathcal{L}[\psi] &= \Delta\,\partial_r^2\psi
   + (2\,i\,a\,m + 6r - 6M)\,\partial_r\psi
   + \partial_\mu\!\big[(1-\mu^2)\,\partial_\mu\psi\big]
   - V\,\psi,\\
V &= \frac{(2\mu - m)^2}{1-\mu^2} - 2.
\end{aligned}
```

The state vector is the pair $(\psi, v)$ on the 2D $(r,\mu)$ grid; RK4 advances
it in time. The two initial time slices supplied by the user only *seed*
$(\psi, v)$.

Working in $\mu=\cos\theta$ turns the angular operator
$\tfrac{1}{\sin\theta}\partial_\theta(\sin\theta\,\partial_\theta)$ into the
Legendre operator
$\partial_\mu[(1-\mu^2)\partial_\mu]=(1-\mu^2)\partial_\mu^2-2\mu\,\partial_\mu$,
and the potential collapses to the perfect square above (note
$(2\mu-m)^2=(m+s\mu)^2$ for spin weight $s=-2$, so $\mathcal{L}$'s angular part
is exactly the spin-weighted spherical-harmonic operator). Every coefficient is
then **rational in $\mu$** — no transcendental functions appear (CHECK 3).

### Spatial grid

- **Radial.** A uniform grid in $x$ mapped to $r$ by the logarithmic map
  $r=M\,e^{x}$, so cells stretch geometrically in $r$: fine near the horizon,
  coarse in the far zone. Built from $r_\min$, $r_\max$, $N_r$; the map
  derivatives satisfy $r'(x)=r''(x)=r$. The domain runs from $r_\min$ *inside*
  the horizon to a large $r_\max$, with ghost cells extending the uniform-$x$
  array at both ends. Radial derivatives use 2nd-order (default) or 4th-order
  (`order=4`) centered stencils in $x$ mapped to $r$ by the chain rule,
  $\partial_r f = r'(x)^{-1}\partial_x f$ and
  $\partial_r^2 f = [\partial_x^2 f - (r''/r')\,\partial_x f]/r'^2$.

- **Radial, log-uniform (opt-in, `rmap="loguniform"`).** The map
  $x=\ln(r/M)+r/r_t$ with a transition radius `r_transition` $=r_t$ keeps log
  spacing ($\approx r\,\Delta x$) for $r\ll r_t$ and becomes uniform
  ($\approx r_t\,\Delta x$) for $r\gg r_t$, so outgoing waves keep a fixed number
  of points per wavelength out to large extraction radii. Here
  $r'(x)=r\,r_t/(r+r_t)$ and $r''(x)=r'(x)\,r_t^2/(r+r_t)^2$; $r(x)$ is found by
  Newton iteration (`Grid.r_of_x`, inverse `Grid.x_of_r`).

- **Angular.** A uniform, *staggered* grid in $\mu$:
  $\mu_j=-1+(j-\tfrac12)\,\Delta\mu$, $\Delta\mu=2/N_\mu$, covering
  $\mu\in(-1,1)$. Staggering keeps the grid off the poles $\mu=\pm1$ where the
  $1/(1-\mu^2)$ potential is singular; regularity there is imposed through ghost
  cells (below). The angular operator is discretized in flux form, evaluating
  $(1-\mu^2)$ at cell faces $\mu_{j\pm1/2}$ for a compact, conservative stencil.
  This angular operator is always 2nd order.

- **Angular, spectral (opt-in, `angular="spectral"`, needs `m`).** $N_\mu$
  Gauss–Jacobi nodes for the weight $(1-\mu)^{|m-2|}(1+\mu)^{|m+2|}$, which is
  the pole behaviour of $_{-2}Y_{\ell m}$. The basis is $_{-2}Y_{\ell m}$ for
  $\ell=\max(|m|,2),\dots$, built from Jacobi polynomials, and the whole angular
  part $\partial_\mu[(1-\mu^2)\partial_\mu]-V$ is applied as one matrix that
  multiplies each basis function by $-(\ell-2)(\ell+3)$ (CHECK 5). The
  quadrature weights `Grid.mu_weights` integrate products of basis functions
  exactly. For $a=0$ the $\ell$ modes do not couple and the angular
  discretization is exact; for $a\neq0$ choose $N_\mu$ a few beyond the highest
  $\ell$ that matters. Use `Grid.to_modes` / `Grid.from_modes` to move between
  node values and $\ell$ coefficients.

Radial ghost width is **2** cells per side for `order=2` (one for the stencils,
two for Kreiss–Oliger dissipation) and **3** for `order=4`. The finite-difference
angular grid uses the same width; the spectral angular grid has no angular
ghost cells (`Grid.ghost_mu = 0`). Slice the interior with `Grid.interior` or
`Grid.mu_interior`, not with `Grid.ghost` in the $\mu$ direction.

### Boundary conditions

- **Inner (excision).** Because the coordinates are horizon-penetrating and
  $r_\min<r_+$, all characteristics at the inner edge point into the hole and no
  physical boundary data is required. Inner radial ghosts are filled by
  polynomial extrapolation in $x$ (exact for quadratics with `order=2`, quartics
  with `order=4`). This is only exact if every *interior* cell also
  sits at $r>r_+$ (see CLAUDE.md's `rmin` gotcha); `TeukolskyRHS(...,
  one_sided_horizon=True)` makes the excision exact regardless of `rmin` by
  overriding the derivative stencil at the first interior column outside
  $r_+$ with a one-sided (outward-only) form, so that column — and hence the
  whole exterior domain — never reads a value from inside the horizon.
- **Outer (Sommerfeld).** An outgoing/radiative condition
  ($\partial_t\psi\approx-\partial_r\psi-\psi/r$, and the same for $v$) replaces
  the evolution equation at the outermost interior column, inside
  `TeukolskyRHS.rhs`. It is exact only as $r\to\infty$; choose $r_\max$ so
  reflections arrive after the physics of interest.
- **Poles ($\mu=\pm1$).** Angular ghosts are filled by reflection across the
  pole with a parity factor $p$: $\psi(\mu_{\rm ghost})=p\,\psi(\mu_{\rm mirror})$.
  For a spin-weight $s=-2$, azimuthal-$m$ field the parity is $p=(-1)^{m}$. This
  is confirmed correct for $\ell=m=2$: the Schwarzschild and Kerr QNM frequencies
  are recovered only with $p=+1$ ([Validation](#validation)); forcing $p=-1$
  shifts the frequency out of tolerance. The spectral angular grid needs no
  pole condition: its basis functions already have the right behaviour there.

### Time integration & stability

Classic explicit **RK4**. The time step follows from the local characteristic
speeds of the principal part, $c_r=\sqrt{\Delta/A}$ and
$c_\mu=\sqrt{(1-\mu^2)/A}$, with radial cell width
$\Delta r_{\rm local}=r'(x)\,\Delta x$ (stored as `Grid.dr_cell`; $=r\,\Delta x$
on the log map):

```math
\Delta t = \mathrm{CFL}\cdot \min_{\rm grid}\;\min\!\Big(\frac{\Delta r_{\rm local}}{c_r},\; \frac{\Delta\mu}{c_\mu}\Big),
\qquad \mathrm{CFL}\lesssim 0.5 .
```

The angular bound is tightest near the equator ($\mu=0$).

On the spectral angular grid the angular bound is instead
$\Delta t_\mu = 2\sqrt{A/\lambda_{\max}}$, where $\lambda_{\max}=\max_\ell
(\ell-2)(\ell+3)$ is the largest angular eigenvalue magnitude, and the angular
filter (below) adds $\Delta t \le 2/\gamma_{\max}$ for its largest damping
rate $\gamma_{\max}$; the CFL factor multiplies the smallest of these limits.

### Dissipation (optional)

Kreiss–Oliger dissipation suppresses high-frequency grid noise. For the
2nd-order scheme, each RHS gets the 4th-difference operator (per direction)

```math
Q f_i = -\frac{\varepsilon}{16}\,\big(f_{i-2} - 4f_{i-1} + 6f_i - 4f_{i+1} + f_{i+2}\big),
\qquad \varepsilon\in[0,1),
```

scaled by the grid spacing; $\varepsilon=0$ disables it (default). With
`order=4` the radial operator is the 6th difference,
$+\tfrac{\varepsilon}{64}(f_{i-3}-6f_{i-2}+15f_{i-1}-20f_i+15f_{i+1}-6f_{i+2}+f_{i+3})$
(note the sign). With `one_sided_horizon=True` the radial dissipation is
switched off on the columns next to the horizon, so it does not read values
from inside it.

The spectral angular grid has no Kreiss–Oliger term in $\mu$. Instead,
`TeukolskyRHS(..., angular_filter=gamma, angular_filter_order=p)` damps basis
function $n$ at the rate $\gamma\,(n/(N_\mu-1))^p$ (default off, $p=16$), which
affects only the highest $\ell$.

### Backends

`TeukolskyRHS(..., backend=...)` selects how the right-hand side is computed;
all three give the same result to round-off (`tests/test_numba_backend.py`).

- `"numpy"` (default) — the reference implementation.
- `"numba"` — the whole right-hand side in one compiled loop
  (`pyteukolsky/_numba_rhs.py`), single core. Needs `numba`.
- `"cuda"` — `numba.cuda` kernels on an NVIDIA GPU
  (`pyteukolsky/_cuda_rhs.py`). `Evolution.advance(n_steps, dt)` copies the
  state to the GPU once, takes `n_steps` steps there and copies it back;
  `evolve()` does the same between recordings and snapshots unless `on_step`
  is given.

The compiled backends need the default ghost widths (at least 2 for `order=2`,
3 for `order=4`). On a 4489 × 16 grid (`order=4`, spectral angular grid) one RK4
step took 176 ms with numpy, 15.8 ms with numba and 1.84 ms with CUDA on a
GTX 1650 Ti.

## Code structure

```
pyteukolsky/
  __init__.py        # public API exports
  grid.py            # Grid: coordinates, FD operators, ghost fills
  equation.py        # TeukolskyRHS: precomputed coefficients + rhs()
  evolve.py          # Evolution: state, RK4 stepping, run loop, detectors, I/O
  initialdata.py     # swsh(), gaussian_pulse(), mode_data(), random_mode_data(), Jacobi polynomials
  diagnostics.py     # project_swsh(), fit_qnm_frequency(), psi4_kinnersley()
  _numba_rhs.py      # backend="numba" kernels
  _cuda_rhs.py       # backend="cuda" kernels
scripts/
  check_equations.py # symbolic verification — source of truth for coefficients
  run_example.py     # end-to-end demo: ringdown of a Gaussian pulse
  single_mode.py     # single-eigenmode (l=m=2) Schwarzschild ringdown and fit
  random_initial_data.py  # random Chebyshev x harmonic data: evolve and save each l
  qnm_excitation.py      # QNM coefficients of such a run, compared with its waveform
  plot_waveforms.py  # plot r psi_4 (or strain) from a saved waveform .npz
  stability_excision_test.py  # long runs: centered vs one-sided horizon stencils
tests/
  test_grid.py           # 26 tests: FD operators, convergence, ghost fills
  test_equation.py       # 27 tests: coefficient arrays, rhs(), excision
  test_evolve.py         # 51 tests: RK4 driver, CFL, detectors, I/O, provenance
  test_validation.py     # 19 tests: SWSH, Schwarzschild QNM, self-convergence
  test_kerr.py           #  5 tests: Kerr QNM vs tables, spin trend, pole parity
  test_spectral_grid.py  # 23 tests: spectral grid, log-uniform map, detectors
  test_numba_backend.py  # 92 tests: numba/CUDA backends vs numpy
  test_initial_data.py   # 20 tests: Chebyshev x harmonic initial data, covariance, script
  test_excitation.py     # 35 tests: QNM excitation coefficients against evolutions
```

### `Grid` (`grid.py`)

Owns the discretization; knows nothing about the physics.

- `__init__(rmin, rmax, Nmu, Nr, ghost=None, M=1.0, order=2, rmap="log",
  r_transition=None, angular="fd", m=None, spin=-2)` — builds the radial array
  `r` from the chosen map and the angular nodes `mu` (both with any ghosts);
  stores `dx`, `drdx`, `d2rdx2`, `dr_cell`, `dmu` (`None` on the spectral grid),
  `mu_weights`, `ghost`, `ghost_mu`, `interior`, and 2D meshes `R`, `MU`.
  `ghost=None` means 2 for `order=2` and 3 for `order=4`; `angular="spectral"`
  needs `m` and also stores `ell`, the $\ell$ of each basis function.
- `x_of_r(r)`, `r_of_x(x)` — the radial map and its inverse.
- `mu_interior` — the interior angular nodes, shape `(Nmu,)`.
- `to_modes(f)`, `from_modes(c)`, `modal_operator(diag)` — spectral grid only:
  node values to $\ell$ coefficients and back, and the matrix that multiplies
  basis function $n$ by `diag[n]`.
- `dr(f)`, `drr(f)` — first/second radial derivatives (chain-ruled through the
  $r(x)$ map); `dr_onesided(f, i)`, `drr_onesided(f, i)` — the outward-only
  forms at column `i`.
- `angular(f)` — the Legendre operator $\partial_\mu[(1-\mu^2)\partial_\mu f]$ in
  flux form (finite-difference grid only).
- `fill_ghosts_r(f, outer="sommerfeld", dt=None)` — extrapolate inner, radiate
  outer.
- `fill_ghosts_mu(f, parity)` — pole reflection with sign `parity` (does
  nothing on the spectral grid).
- `ko_dissipation_r(f, epsilon)`, `ko_dissipation_mu(f, epsilon)` — KO
  dissipation (4th difference, or the 6th difference radially at `order=4`).

### `TeukolskyRHS` (`equation.py`)

Encapsulates the PDE for fixed $(M,a,m)$ — the heart of the solver.

- `__init__(grid, M, a, m, dissipation=0.0, one_sided_horizon=False,
  angular_filter=0.0, angular_filter_order=16, backend="numpy")` — precomputes
  the coefficient arrays `Sigma = R**2 + a**2*MU**2`, `Delta`, `A`,
  `invA = 1/A`, `Cv = 4*R + 4i*a*MU + 6M`, the $\psi_r$ coefficient
  `Cr = 2iam+6r-6M`, `B = 4Mr`, and `V = (2*MU - m)**2/(1 - MU**2) - 2`; sets
  the pole parity `self.parity = (-1)**m` and the first exterior column
  `i_exc`. All coefficients are polynomial/rational in $\mu$. On the spectral
  grid (which must have been built with the same `m`) it also builds the
  angular matrix `ang_matrix` with eigenvalues `ang_eig`, and the filter
  matrix if `angular_filter > 0`. `backend` is `"numpy"`, `"numba"` or
  `"cuda"` ([Backends](#backends)).
- `rhs(psi, v) -> (dpsi_dt, dv_dt)` — fills ghosts, forms spatial derivatives,
  assembles `dv_dt = invA*(L + B*dr(v) + Cv*v)` and `dpsi_dt = v`, applies the
  Sommerfeld condition at the outer column, and adds dissipation and the
  angular filter if enabled. The compiled backends leave the output's ghost
  cells zero.

### `Evolution` (`evolve.py`)

The user-facing driver.

- `__init__(rhs)` — holds the `TeukolskyRHS`, grid, and state `(psi, v, t)`.
- `set_initial_data(psi0, psi1, dt_init)` — seed `psi = psi1`,
  `v = (psi1 - psi0)/dt_init` (pass the same array twice for $v=0$).
- `set_state(psi, v, t=0.0)` — seed `psi` and `v` directly (arrays or callables
  `f(R, MU)`).
- `add_detector(r_extract, npoints=2)` — register an extraction radius.
  `npoints=2` interpolates linearly in $r$; an even `npoints > 2` uses Lagrange
  interpolation in $x$ over that many points (use 6 or more with `order=4`).
- `cfl_dt(cfl=0.5)` — the CFL-limited time step.
- `step(dt)` — one RK4 update.
- `advance(n_steps, dt)` — `n_steps` RK4 steps without recording anything; on
  CUDA the state stays on the GPU in between.
- `evolve(t_final, cfl=0.5, dt=None, record_every=1, snapshot_every=None,
  on_step=None, snapshot_writer=None)` — main loop: records detector time
  series and, optionally, full-grid snapshots (in memory, or streamed to disk
  by a `SnapshotWriter`).
- Results: `times`, `waveforms` (dict `{r_extract: array (Nt, Nmu)}`),
  `waveforms_v` (the same for $v$), optional `snapshots`.
- `provenance(**extra)` — the run parameters (grid, physics, backend, `cfl`,
  `dt`, `t_final`, git commit) as a dict, to store with the outputs.
- `save_waveforms(path, provenance=None)` / `save_snapshots(path, provenance=None)`
  — separate `.npz` files (waveforms small/long-lived; snapshots
  large/checkpoint-style). On the spectral grid the waveform file also holds
  `mu_weights`.

`SnapshotWriter(path, grid, n_snap, ...)` streams snapshots to a disk-backed
`.npy` file plus a metadata `.npz` (with `mu_weights` on the spectral grid);
`SnapshotWriter.count_snapshots(...)` gives the `n_snap` an `evolve()` call
will need. `n_evolve_steps(t_final, dt, t0=0.0)` gives the number of RK4 steps
`evolve()` takes at fixed `dt` (including the last, possibly shorter, step).

### Initial data (`initialdata.py`)

- `swsh(spin, ell, m, mu)` — spin-weighted spherical harmonic
  $_sY_{\ell m}(\mu)$ at $\varphi=0$ for $s=-2$ and any $\ell\ge2$, from the
  Wigner $d$-function,
  $_{s}Y_{\ell m}(\theta)=\sqrt{(2\ell+1)/4\pi}\,d^\ell_{-s,m}(\theta)$, written
  through a Jacobi polynomial evaluated by its recurrence (accurate to
  round-off at high $\ell$). Normalised so $2\pi\int_{-1}^{1}Y^2\,d\mu=1$.
  Returns a real array.
- `gaussian_pulse(grid, r0, sigma_r, ell=2, m=2, spin=-2, sigma_mu=None, amplitude=1.0)`
  — $\psi=A\exp(-((r-r_0)/\sigma_r)^2)\,{_{-2}Y_{\ell m}}(\mu)$. Optional
  `sigma_mu` adds $\exp(-(\mu/\sigma_\mu)^2)$ to suppress the field near the poles
  where $V$ is large.
- `window_chebyshev_profile(coefficients, r, r_inner, r_outer)` — radial profile
  $W(r)\sum_k c_k T_k(x)$ and its $r$-derivative, with
  $x = 2(r-r_\mathrm{in})/(r_\mathrm{out}-r_\mathrm{in})-1$ and the smooth window
  $W = \exp(1 - 1/(1-x^2))$; zero outside $[r_\mathrm{in}, r_\mathrm{out}]$.
- `mode_data(grid, ells, m, psi_coefficients, v_coefficients, r_inner, r_outer, spin=-2)` —
  $\psi = \sum_\ell W(r)\sum_k c^\psi_{\ell k}T_k(x)\,{_{-2}Y_{\ell m}}(\mu)$ and
  $v=\partial_t\psi$ likewise with $c^v_{\ell k}$; the data are rebuilt exactly
  from the coefficient arrays, shape `(len(ells), n_radial)`, real or complex
  (all-zero $c^v$ gives time-symmetric data). On the spectral angular grid it
  raises if `m` is not the grid's or an $\ell$ is outside the grid's basis
  (`grid.ell`), since the grid would then hold a different function.
- `random_mode_data(grid, ells, m, n_radial, r_inner, r_outer, decay=None,
  ell_amplitudes=None, v_amplitude=None, covariance=None, seed=None, spin=-2)` —
  `mode_data` with real Gaussian coefficients of zero mean. By default they are
  independent, $c^\psi_{\ell k}\sim N(0,1)\,s_\ell\,e^{-k/\mathrm{decay}}$ (`decay`
  defaults to 4) and $c^v_{\ell k}$ the same times `v_amplitude` (default 1; 0 for
  time-symmetric data).
  `covariance` draws them from a multivariate Gaussian instead: an $N\times N$
  matrix ($N$ = `len(ells) * n_radial`, index $\ell_{\rm index}\,n_{\rm radial}+k$)
  is used for $\psi$ and $v$ independently, a $2N\times 2N$ matrix is the
  covariance of the joint vector $[c^\psi, c^v]$ and so also correlates $\psi$
  with $v$. Options the covariance would override (`decay`, `ell_amplitudes`, and
  `v_amplitude` with a joint covariance) raise if given with it. Returns `(psi, v, coefficients)`, where `coefficients` holds
  everything needed to call `mode_data` again. Keep `r_inner` outside the horizon.

### Diagnostics (`diagnostics.py`)

- `project_swsh(psi_mu, mu, swsh_profile, weights=None)` — project a detector's
  $\mu$-profile onto a SWSH,
  $\psi_{\ell m}(t)=\int_{-1}^{1}\psi_m(t,\mu)\,\overline{Y(\mu)}\,d\mu$. Pass
  `weights=grid.mu_weights` (required on the spectral grid, where it makes the
  projection exact); without it, it uses the midpoint rule and raises if `mu`
  is not uniformly spaced. Handles shape `(Nmu,)` or `(Nt, Nmu)`. The integral
  is over $\mu$ only, so for $\psi=f\,{_{-2}Y_{\ell m}}$ it returns $f/2\pi$.
- `psi4_kinnersley(psi_m, r, mu, M, a, m, phi=0.0)` — convert the evolved
  field to $\psi_4$ in the Kinnersley tetrad, $\Delta^2\psi_m e^{im\varphi}/\zeta^4$,
  which falls off as $1/r$ (CHECK 4).
- `fit_qnm_frequency(times, psi_t, t_start, t_end)` — extract $(\omega_R,
  \omega_I)$ from a waveform slice. For **real** signals (Schwarzschild) it fits
  a damped cosine via `scipy.optimize.curve_fit`; for **complex** signals
  (Kerr) it does linear regression on $\log|\psi|$ and the unwrapped phase.
  Returns $(\omega_R>0,\ \omega_I<0)$.

### QNM excitation coefficients (`excitation.py`)

For $a=0$ and one $\ell$, `excitation_coefficient(omega_n, ell, r_grid, psi0, dpsi0_dr, v0,
r_match=2.3, check_inner_edge=True)`
returns the complex amplitude $C_n$ with which the QNM of frequency $\omega_n$ appears in the
evolution of the initial data $(\psi_0, v_0)$ (their $\ell$-coefficients on `r_grid`, which
must cover the whole support, inner and outer edge, and lie outside $r=2$: a grid that stops
inside the support raises; pass `check_inner_edge=False` for data that extend down to the
horizon; `dpsi0_dr=None` takes the derivative by finite differences). `r_match` is the radius
where the Wronskian is evaluated; it loses accuracy as $e^{2|\mathrm{Im}\omega| r_{\rm match}}$,
so keep the default close to the horizon. `omega_n` only has to be within $10^{-3}$ of the QNM frequency: the
zero of $pW$ near it is located and used, and a frequency that is not near a zero raises. It is the residue of the radial Green's function,
$C_n = i I(\omega_n)/(pW)'(\omega_n)$, with $I$ the overlap of the Laplace-transform source
with the solution regular at the horizon and $pW$ the scaled Wronskian of that solution and
the outgoing one. At a radius $r$ outside the support the field contains
$C_n R_{\rm up}(\omega_n, r) e^{-i\omega_n t}$ (`pyteukolsky.excitation.outgoing_solution(omega, ell, r)`
gives $R_{\rm up}$; it is not exported at the top level), and
the waveform $r\psi$ at large $r$ contains $C_n e^{-i\omega_n u}$, with the retarded time
$u = t - r - 4M\ln(r/2M)$ ($t$ the ingoing Kerr-Schild time of the solver); this definition of
$u$ fixes the phase of $C_n$. The derivation, the
numerical method and the checks are in `docs/qnm_excitation.tex` (build the PDF with
`latexmk -pdf qnm_excitation` in `docs/`; it is not kept in the repository);
`tests/test_excitation.py` compares $C_0$ with fits to evolutions.

For the data of `mode_data` there is a shorter way:
- `mode_data_excitation(ells, psi_coefficients, v_coefficients, r_inner, r_outer,
  n_overtones=3, frequencies=None, n_points=4001)` takes the same coefficient arrays as `mode_data` and returns
  the frequencies, the coefficients $C_n$ and the coefficients of the mirror
  modes $e^{+i\bar\omega_n t}$ for every $\ell$ and $n < $ `n_overtones`.
  `frequencies` (shape `(len(ells), n_overtones)`) replaces the built-in table, and
  `n_points` is the number of radial points on the support for the overlap integral. Each
  $(\ell, n)$ takes about 3 s (16 evaluations of $pW$ on a circle around
  $\omega_n$, cached for later calls with the same frequency), so 3 $\ell$ with
  3 overtones take about half a minute.
- `ringdown_signal(times, ell, frequencies, coefficients, mirror_coefficients,
  radius=None, r_outer=None)` is the predicted QNM part of the $\ell$-coefficient
  of $\psi$ at a radius outside the support (inside it the sum is not the field;
  with `r_outer` given such a radius raises), or of $r\psi$ at infinity against
  the retarded time $u = t - r - 4M\ln(r/2M)$.
- `qnm_frequency(ell, n)` gives $\omega_n$ from a built-in table ($\ell=2..8$,
  $n=0..5$), and otherwise from the optional `qnm` package
  (`pip install "pyteukolsky[qnm]"`). `find_qnm_frequency(ell, guess,
  tolerance=1e-12, max_iterations=40)` finds a zero of $pW$ near a guess with
  this module alone (secant method).

## Validation

The solver is tested at every layer (298 tests total; run with `pytest`):

| Layer | File | What it checks |
|---|---|---|
| Grid & operators | `test_grid.py` | FD operators reach 2nd- (and 4th-) order convergence against analytic functions |
| RHS | `test_equation.py` | coefficient arrays match `check_equations.py`; `rhs()` linearity |
| Evolution | `test_evolve.py` | RK4 driver, CFL, detectors, snapshot/waveform I/O |
| Schwarzschild | `test_validation.py` | SWSH normalization, $a=0$ QNM, $N_r$ self-convergence |
| Kerr | `test_kerr.py` | $a\neq0$ QNM vs. tables, prograde-spin trend, pole parity |
| Spectral grid, log-uniform map | `test_spectral_grid.py` | exact $\ell$ projections and angular eigenvalues, map derivatives, Lagrange detectors, $a=0$ QNM |
| Backends | `test_numba_backend.py` | numba and CUDA match numpy to round-off (skipped without numba or a GPU) |
| Initial data | `test_initial_data.py` | Chebyshev × harmonic data: derivative, exact $\ell$ projection, rejected inputs, covariance of the random coefficients, the script |
| QNM excitation | `test_excitation.py` | radial solutions, Wronskian zeros at the QNM frequencies, the $n=0$ coefficient against fits to evolutions, the functions for `mode_data` and the script |

**Schwarzschild $\ell=m=2$.** Extracted $M\omega = 0.3717 - 0.0904\,i$ vs. the
known $0.3737 - 0.0890\,i$ (<2% error at $N_r=100$, $N_\mu=16$); the $N_r$
self-convergence ratio exceeds 3 (2nd order). With `order=4`, the spectral
angular grid ($N_\mu=8$) and the log-uniform map ($N_r=500$,
$r_t=20\,M$), the test suite requires the frequency within 0.5% (real part)
and 1% (imaginary part).

**Kerr $\ell=m=2$.** No new solver code is needed — `TeukolskyRHS` already
carries the full $a$-dependence, so the 2D $(r,\mu)$ evolution captures the
spin-weighted *spheroidal* angular structure automatically (the $a^2\omega^2\mu^2$
coupling enters through $A$ acting on $\partial_t v$). Projecting onto the
spherical $_{-2}Y_{2m}$ still isolates the dominant $\ell=2$ content. Because the
Kerr field is genuinely complex, the complex-path fit is used. At $N_r=120$,
$N_\mu=24$:

| $a/M$ | code $M\omega$ | published $M\omega$ | $\omega_R$ error |
|---|---|---|---|
| 0.5 | $0.4597 - 0.0878\,i$ | $0.4641 - 0.0846\,i$ | ~0.9% |
| 0.9 | $0.6687 - 0.0643\,i$ | $0.6716 - 0.0649\,i$ | ~0.4% |

The pole-parity factor $(-1)^m$ is validated explicitly: forcing the wrong sign
shifts $M\omega_R$ by ~0.05, out of tolerance.

## References

- M. Campanelli, G. Khanna, P. Laguna, J. Pullin & M. P. Ryan,
  *Phys. Rev. D* (2001), [arXiv:gr-qc/0010034v2](https://arxiv.org/abs/gr-qc/0010034v2)
  — the formalism and initial-data prescription this code follows.
- S. A. Teukolsky, *Astrophys. J.* **185**, 635 (1973) — the original
  perturbation equation.
- E. Berti, V. Cardoso & C. M. Will, *Phys. Rev. D* **73**, 064030 (2006),
  [arXiv:gr-qc/0512160](https://arxiv.org/abs/gr-qc/0512160)
  ([tabulated QNM data](https://pages.jh.edu/eberti2/ringdown/)) — reference QNM
  frequencies.
- E. W. Leaver, *Proc. R. Soc. Lond. A* **402**, 285 (1985) — the
  continued-fraction method used to compute those frequencies.
- N. Andersson, *Phys. Rev. D* **55**, 468 (1997),
  [arXiv:gr-qc/9607064](https://arxiv.org/abs/gr-qc/9607064), and E. Berti &
  V. Cardoso, *Phys. Rev. D* **74**, 104020 (2006),
  [arXiv:gr-qc/0605118](https://arxiv.org/abs/gr-qc/0605118) — QNM excitation
  from the residues of the Green's function, the approach of `excitation.py`.
  The full bibliography of the derivation is `docs/qnm_excitation.bib`.

## Notes

- `scripts/check_equations.py` is the committed source of truth for every
  coefficient; keep equation cross-references pointing at it.
- `scripts/run_example.py` output (`*.gif`, `*.npz`, `*_static.png`) is gitignored.
