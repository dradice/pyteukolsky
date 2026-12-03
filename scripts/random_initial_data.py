"""
random_initial_data.py -- evolve Chebyshev x spin-weighted-harmonic initial data
on Schwarzschild and save the waveform of each l.

The initial data are

    psi = sum_l W(r) sum_k c_lk T_k(x) _{-2}Y_lm(mu),      v = d_t psi likewise,

Chebyshev polynomials T_k in the radius under a smooth window W that vanishes
outside [r_inner, r_outer], times one harmonic per l (pyteukolsky.mode_data).
The coefficients c_lk are either drawn at random (pyteukolsky.random_mode_data)
or taken from a file saved by an earlier run of this script, which reproduces
that run's data exactly.

The run uses the log-uniform radial map and the spectral angular grid at
4th order. It writes <stem>.npz with

    times                      output times
    mode_l<l>_r<radius>        the l-coefficient of psi at each extraction radius
    waveform_<radius>          psi(t, mu) at each extraction radius
    psi_coefficients, v_coefficients, ells, m, r_inner, r_outer
                               everything needed to rebuild the initial data
    data_from, seed, n_radial, decay, ell_amplitudes, v_amplitude, covariance_file
                               how the coefficients were drawn (data_from is
                               "random", or the file given to --coefficients)
    M, a, dt, t_final, ...     run parameters (Evolution.provenance())

Examples
--------
A random run with l = 2, 3, 4 (a few seconds with numba):

    ~/local/miniforge/bin/python scripts/random_initial_data.py

Time-symmetric l = 2 data (v = 0) from another seed:

    ~/local/miniforge/bin/python scripts/random_initial_data.py \\
        --ells 2 --v_amplitude 0 --seed 11 --stem l2_symmetric

Rougher data closer to the hole, with l = 4 twice as strong as l = 2 and 3:

    ~/local/miniforge/bin/python scripts/random_initial_data.py \\
        --r_inner 2.5 --r_outer 12 --n_radial 16 --decay 8 \\
        --ell_amplitudes 1 1 2 --stem rough

Repeat a saved run exactly, on a finer grid and on the GPU:

    ~/local/miniforge/bin/python scripts/random_initial_data.py \\
        --coefficients random_data.npz --far_spacing 0.25 --backend cuda \\
        --stem random_data_fine

Coefficients drawn from a multivariate Gaussian with a covariance of your
choice, saved beforehand with np.save (shape (N, N) or (2N, 2N), with
N = number of l times n_radial; see pyteukolsky.random_mode_data):

    ~/local/miniforge/bin/python scripts/random_initial_data.py \\
        --ells 2 3 --n_radial 8 --covariance my_covariance.npy --stem correlated

Extract farther out and run longer (keep rmax beyond the largest radius plus
the run time, so that nothing returns from the outer boundary):

    ~/local/miniforge/bin/python scripts/random_initial_data.py \\
        --r_extract 50 100 200 --rmax 600 --t_final 350

In Python, the same data come from

    psi, v, coefficients = random_mode_data(grid, (2, 3, 4), 2, n_radial=12,
                                            r_inner=3.0, r_outer=20.0, seed=1)
    psi, v = mode_data(grid, (2,), 2, [[1.0, 0.0, -0.5]], [[0.0, 0.0, 0.0]],
                       3.0, 20.0)       # chosen coefficients, time-symmetric
"""
import argparse

import numpy as np

from pyteukolsky import (Grid, TeukolskyRHS, Evolution, swsh, mode_data,
                         random_mode_data)

M = 1.0
RMIN = 1.997                 # inner edge of the grid, just inside the horizon r = 2M
TRANSITION_RADIUS = 20.0     # the log-uniform map is uniform beyond this
# defaults of the options that describe the random data
DATA_DEFAULTS = dict(ells=[2, 3, 4], m=2, n_radial=12, r_inner=3.0, r_outer=20.0,
                     decay=None, ell_amplitudes=None, v_amplitude=None, covariance=None, seed=1)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    data = p.add_argument_group(
        "initial data", "not used with --coefficients, where giving any of them is an error")
    data.add_argument("--ells", type=int, nargs="+", default=None, help="l values (default 2 3 4)")
    data.add_argument("--m", type=int, default=None, help="azimuthal number (default 2)")
    data.add_argument("--n_radial", type=int, default=None,
                      help="Chebyshev terms per l (default 12)")
    data.add_argument("--r_inner", type=float, default=None,
                      help="inner edge of the support, outside r = 2 (default 3)")
    data.add_argument("--r_outer", type=float, default=None,
                      help="outer edge of the support (default 20)")
    data.add_argument("--decay", type=float, default=None,
                      help="coefficients fall off as exp(-k/decay); larger is rougher (default 4)")
    data.add_argument("--ell_amplitudes", type=float, nargs="+", default=None,
                      help="scale of each l (default 1 for all)")
    data.add_argument("--v_amplitude", type=float, default=None,
                      help="size of v = d_t psi relative to psi; 0 is time-symmetric (default 1)")
    data.add_argument("--covariance", default=None,
                      help=".npy file with the covariance matrix of the coefficients (see "
                           "random_mode_data); cannot be combined with --decay or "
                           "--ell_amplitudes")
    data.add_argument("--seed", type=int, default=None,
                      help="seed of the random coefficients (default 1)")
    p.add_argument("--coefficients", default=None,
                   help=".npz of an earlier run: rebuild its initial data exactly")
    run = p.add_argument_group("run")
    run.add_argument("--rmax", type=float, default=300.0, help="outer boundary")
    run.add_argument("--far_spacing", type=float, default=0.5,
                     help="radial spacing beyond r = 20 M")
    run.add_argument("--r_extract", type=float, nargs="+", default=[30.0, 60.0],
                     help="extraction radii")
    run.add_argument("--t_final", type=float, default=150.0)
    run.add_argument("--cfl", type=float, default=0.4)
    run.add_argument("--diss", type=float, default=0.1, help="Kreiss-Oliger dissipation")
    run.add_argument("--backend", default=None, choices=("numpy", "numba", "cuda"),
                     help="default: numba if installed, otherwise numpy")
    run.add_argument("--dt_output", type=float, default=0.25, help="spacing of output times")
    run.add_argument("--stem", default="random_data", help="output file is <stem>.npz")
    args = p.parse_args(argv)
    given = [name for name in DATA_DEFAULTS if getattr(args, name) is not None]
    if args.coefficients is not None and given:
        p.error("--coefficients rebuilds the data of a saved run; these options would be "
                "ignored: " + ", ".join("--" + name for name in given))
    for name, default in DATA_DEFAULTS.items():
        if getattr(args, name) is None:
            setattr(args, name, default)
    if args.coefficients is None and not 2.0 * M < args.r_inner < args.r_outer:
        p.error(f"need 2M < r_inner < r_outer, got {args.r_inner} and {args.r_outer}")
    return args


def default_backend():
    try:
        import numba  # noqa: F401
        return "numba"
    except ImportError:
        return "numpy"


def make_grid(rmax, far_spacing, ells, m):
    """Log-uniform radial map with the given far-zone spacing; spectral angular
    grid with just enough basis functions for the largest l."""
    probe = Grid(RMIN, rmax, Nmu=4, Nr=10, rmap="loguniform",
                 r_transition=TRANSITION_RADIUS)
    x_spacing = far_spacing / TRANSITION_RADIUS
    n_radial_points = int(round((probe.x_of_r(rmax) - probe.x_of_r(RMIN)) / x_spacing))
    lowest_ell = max(abs(m), 2)
    n_angular = max(ells) - lowest_ell + 1
    return Grid(RMIN, rmax, Nmu=n_angular, Nr=n_radial_points, order=4,
                rmap="loguniform", r_transition=TRANSITION_RADIUS, angular="spectral", m=m)


def initial_data(args, grid_for):
    """(grid, psi, v, coefficients, how): random, or rebuilt from a saved run.
    `how` records how the data were made, for the output file."""
    if args.coefficients is not None:
        saved = np.load(args.coefficients)
        ells, m = tuple(int(ell) for ell in saved["ells"]), int(saved["m"])
        r_inner, r_outer = float(saved["r_inner"]), float(saved["r_outer"])
        grid = grid_for(ells, m)
        psi, v = mode_data(grid, ells, m, saved["psi_coefficients"], saved["v_coefficients"],
                           r_inner, r_outer)
        coefficients = dict(psi=saved["psi_coefficients"], v=saved["v_coefficients"],
                            ells=ells, m=m, r_inner=r_inner, r_outer=r_outer)
        return grid, psi, v, coefficients, dict(data_from=str(args.coefficients))
    grid = grid_for(tuple(args.ells), args.m)
    covariance = None if args.covariance is None else np.load(args.covariance)
    psi, v, coefficients = random_mode_data(
        grid, tuple(args.ells), args.m, args.n_radial, args.r_inner, args.r_outer,
        decay=args.decay, ell_amplitudes=args.ell_amplitudes,
        v_amplitude=args.v_amplitude, covariance=covariance, seed=args.seed)
    # How the coefficients were drawn. NaN marks an option that did not apply:
    # decay and ell_amplitudes with a covariance, v_amplitude with a joint one.
    n_coefficients = len(args.ells) * args.n_radial
    joint_covariance = covariance is not None and covariance.shape[0] == 2 * n_coefficients
    if covariance is not None:
        decay, ell_amplitudes = np.nan, np.full(len(args.ells), np.nan)
    else:
        decay = 4.0 if args.decay is None else args.decay
        ell_amplitudes = (np.ones(len(args.ells)) if args.ell_amplitudes is None
                          else np.array(args.ell_amplitudes, dtype=float))
    v_amplitude = np.nan if joint_covariance else (1.0 if args.v_amplitude is None
                                                   else args.v_amplitude)
    how = dict(data_from="random", seed=args.seed, n_radial=args.n_radial, decay=decay,
               ell_amplitudes=ell_amplitudes, v_amplitude=v_amplitude,
               covariance_file="" if args.covariance is None else str(args.covariance))
    return grid, psi, v, coefficients, how


def main(argv=None):
    args = parse_args(argv)
    backend = args.backend or default_backend()
    grid, psi, v, coefficients, how = initial_data(
        args, lambda ells, m: make_grid(args.rmax, args.far_spacing, ells, m))
    ells, m = coefficients["ells"], coefficients["m"]

    evo = Evolution(TeukolskyRHS(grid, M, 0.0, m, dissipation=args.diss,
                                 one_sided_horizon=True, backend=backend))
    evo.set_state(psi, v)
    for radius in args.r_extract:
        evo.add_detector(radius, npoints=6)

    dt = evo.cfl_dt(args.cfl)
    record_every = max(1, int(round(args.dt_output / dt)))
    print(f"grid   : Nr = {grid.Nr}, Nmu = {grid.Nmu} (l = {int(grid.ell[0])}..{int(grid.ell[-1])}), "
          f"r from {RMIN} to {args.rmax} M, backend {backend}")
    print(f"data   : l = {list(ells)}, m = {m}, support {coefficients['r_inner']} to "
          f"{coefficients['r_outer']} M, {coefficients['psi'].shape[1]} Chebyshev terms per l")
    print(f"evolve : to t = {args.t_final} M with dt = {dt:.4f} M, output every {record_every * dt:.3f} M")
    evo.evolve(args.t_final, cfl=args.cfl, dt=dt, record_every=record_every)

    # l-coefficient of psi at each radius: 2 pi sum_k w_k Y_l(mu_k) psi(mu_k)
    mu = grid.mu_interior
    modes = {}
    print("largest |l-coefficient of psi| at each radius:")
    for radius in args.r_extract:
        for ell in ells:
            projector = 2 * np.pi * grid.mu_weights * swsh(-2, ell, m, mu)
            modes[f"mode_l{ell}_r{radius:g}"] = evo.waveforms[radius] @ projector
        row = "  ".join(f"l={ell}: {np.max(np.abs(modes[f'mode_l{ell}_r{radius:g}'])):.3e}"
                        for ell in ells)
        print(f"  r = {radius:g} M   {row}")

    path = args.stem + ".npz"
    evo.save_waveforms(path, provenance=evo.provenance(
        psi_coefficients=coefficients["psi"], v_coefficients=coefficients["v"],
        ells=np.array(ells), r_inner=coefficients["r_inner"], r_outer=coefficients["r_outer"],
        far_spacing=args.far_spacing, **how, **modes))
    print(f"saved  : {path}")
    return path


if __name__ == "__main__":
    main()
