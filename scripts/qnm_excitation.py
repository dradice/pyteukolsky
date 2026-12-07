"""
qnm_excitation.py -- predict the quasinormal-mode content of a run from its
initial data, and compare it with the evolved waveform.

Input: the .npz written by scripts/random_initial_data.py, which holds the
Chebyshev coefficients of the initial data and the l-coefficient of psi at each
extraction radius. For every l the script

  1. computes the excitation coefficients C_n of the modes n = 0, 1, ... from
     the initial data alone (pyteukolsky.mode_data_excitation), and prints
     omega_n, |C_n| and arg C_n;
  2. for every extraction radius r, predicts the n = 0 amplitude there,
     C_0 R_up(omega_0, r), and compares it with a least-squares fit of the
     evolved waveform with the QNM frequencies held fixed.

It writes <stem>.npz with the frequencies, the coefficients, the predicted and
fitted complex amplitudes A_0 of exp(-i omega_0 t) (referred to t = 0), and the
predicted QNM signal at each radius. The printed amplitudes are |A_0| times
|exp(-i omega_0 t)| at the start of the fit, the size of the mode there.

The fit starts once the signal from the whole support has passed the detector
and the higher overtones have decayed: by default at t = r + r_outer + 40 M.
A radius is skipped when the run ends less than 20 M after that, so run long
enough (and keep rmax far enough that nothing returns from the outer boundary).

Examples
--------
Make a run, then analyse it (the default run records at r = 30 and 60 M):

    ~/local/miniforge/bin/python scripts/random_initial_data.py --t_final 200
    ~/local/miniforge/bin/python scripts/qnm_excitation.py random_data.npz

Only the fundamental and first overtone, with a later fit start:

    ~/local/miniforge/bin/python scripts/qnm_excitation.py random_data.npz \\
        --n_overtones 2 --fit_start 130

Time-symmetric l = 2 data on a finer grid, then the comparison:

    ~/local/miniforge/bin/python scripts/random_initial_data.py --ells 2 \\
        --v_amplitude 0 --far_spacing 0.25 --t_final 200 --stem l2
    ~/local/miniforge/bin/python scripts/qnm_excitation.py l2.npz

In Python, from the coefficients returned by random_mode_data:

    psi, v, c = random_mode_data(grid, (2, 3), 2, n_radial=12, r_inner=3.0,
                                 r_outer=20.0, seed=1)
    result = mode_data_excitation(c["ells"], c["psi"], c["v"], c["r_inner"], c["r_outer"])
    result["frequencies"][0, 0]     # omega of l = 2, n = 0
    result["coefficients"][0, 0]    # its excitation coefficient C_0
    # predicted QNM signal of l = 2 at r = 30 M:
    signal = ringdown_signal(times, 2, result["frequencies"][0], result["coefficients"][0],
                             result["mirror_coefficients"][0], radius=30.0)
"""
import argparse
import os

import numpy as np

from pyteukolsky import mode_data_excitation, ringdown_signal
from pyteukolsky.excitation import outgoing_solution

OVERTONE_DECAY_MARGIN = 40.0     # M, after the last part of the data has passed
SHORTEST_FIT_WINDOW = 20.0       # M


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", help=".npz written by scripts/random_initial_data.py")
    p.add_argument("--n_overtones", type=int, default=3,
                   help="modes n = 0 .. n_overtones - 1 for each l (default 3)")
    p.add_argument("--fit_start", type=float, default=None,
                   help="start of the fit window (default r + r_outer + 40 M for each radius)")
    p.add_argument("--stem", default=None, help="output is <stem>.npz (default <run>_excitation)")
    return p.parse_args(argv)


def fit_fixed_frequencies(times, signal, frequencies):
    """Least-squares amplitudes of exp(-i omega_n t) and of the mirror modes
    exp(+i conj(omega_n) t); returns (amplitudes, mirror_amplitudes)."""
    columns = []
    for omega in frequencies:
        columns += [np.exp(-1j * omega * times), np.exp(1j * np.conj(omega) * times)]
    solution = np.linalg.lstsq(np.array(columns).T, signal.astype(complex), rcond=None)[0]
    return solution[0::2], solution[1::2]


def main(argv=None):
    args = parse_args(argv)
    run = np.load(args.run)
    ells = [int(ell) for ell in run["ells"]]
    r_inner, r_outer = float(run["r_inner"]), float(run["r_outer"])
    times = run["times"]

    result = mode_data_excitation(ells, run["psi_coefficients"], run["v_coefficients"],
                                  r_inner, r_outer, n_overtones=args.n_overtones)
    print(f"initial data: l = {ells}, support {r_inner} to {r_outer} M")
    print("excitation coefficients (the waveform r psi_l at large r contains C_n exp(-i omega_n u)):")
    for row, ell in enumerate(ells):
        for n in range(args.n_overtones):
            omega, c_n = result["frequencies"][row, n], result["coefficients"][row, n]
            print(f"  l={ell} n={n}  omega = {omega.real:.6f} {omega.imag:+.6f}i   "
                  f"|C_n| = {abs(c_n):.6e}   arg C_n = {np.angle(c_n):+.4f}")

    radii = sorted(float(key.split("_r")[1]) for key in run.files if key.startswith(f"mode_l{ells[0]}_r"))
    output = dict(ells=np.array(ells), frequencies=result["frequencies"],
                  coefficients=result["coefficients"],
                  mirror_coefficients=result["mirror_coefficients"], radii=np.array(radii))
    print("n = 0 amplitude at each radius at the start of the fit, predicted against fitted:")
    for radius in radii:
        fit_start = args.fit_start if args.fit_start is not None else radius + r_outer + OVERTONE_DECAY_MARGIN
        window = times >= fit_start
        if not window.any() or times[-1] - fit_start < SHORTEST_FIT_WINDOW:
            print(f"  r = {radius:g} M: skipped, the run ends at t = {times[-1]:.0f} M, less than "
                  f"{SHORTEST_FIT_WINDOW:.0f} M after the fit start {fit_start:.0f} M")
            continue
        for row, ell in enumerate(ells):
            frequencies = result["frequencies"][row]
            fitted, _ = fit_fixed_frequencies(times[window], run[f"mode_l{ell}_r{radius:g}"][window],
                                              frequencies)
            predicted = result["coefficients"][row, 0] * outgoing_solution(complex(frequencies[0]), ell, radius)[0]
            difference = abs(fitted[0] / predicted - 1)
            decay = np.exp(frequencies[0].imag * fit_start)      # |exp(-i omega_0 t)| at the fit start
            print(f"  r = {radius:g} M  l={ell}  t = {fit_start:.0f} M  "
                  f"predicted = {abs(predicted) * decay:.6e}  fitted = {abs(fitted[0]) * decay:.6e}  "
                  f"relative difference = {difference:.1e}")
            output[f"predicted_l{ell}_r{radius:g}"] = predicted
            output[f"fitted_l{ell}_r{radius:g}"] = fitted[0]
            output[f"signal_l{ell}_r{radius:g}"] = ringdown_signal(
                times, ell, frequencies, result["coefficients"][row],
                result["mirror_coefficients"][row], radius=radius, r_outer=r_outer)

    stem = args.stem or os.path.splitext(args.run)[0] + "_excitation"
    np.savez(stem + ".npz", times=times, **output)
    print(f"saved  : {stem}.npz")
    return stem + ".npz"


if __name__ == "__main__":
    main()
