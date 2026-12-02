"""
Fused Numba kernel for TeukolskyRHS.rhs (backend="numba").

Computes exactly what the numpy path in equation.py computes, in one
compiled pass and without full-array temporaries:

  1. copy (psi, v) into work buffers and fill their ghost cells
     (radial extrapolation, then angular pole reflection for angular="fd");
  2. radial derivatives with the order-2 or order-4 centered stencils, the
     one-sided override on the excision columns, the angular operator
     (2nd-order flux form minus V, or the spectral matrix);
  3. d_t psi = v,  d_t v = invA (L + B v_r + Cv v), Sommerfeld at the
     outermost interior column;
  4. Kreiss-Oliger dissipation in r (masked at the excision columns) and in
     mu (fd), or the modal filter (spectral).

Only interior cells of the output are written; ghost cells of the output
are set to zero. The ghost cells of the state are refilled from the interior
at every evaluation, so the interior evolution is unaffected.

The numpy implementation is the reference; tests/test_numba_backend.py checks
that the two agree to round-off for every order / angular combination.
"""

import numpy as np
from numba import njit


@njit(cache=True, fastmath=True)
def _fill_ghosts(f, g, gm, Nr, Nmu, order, parity):
    NM = f.shape[0]
    # radial, every row
    n = Nr + g
    for j in range(NM):
        if order == 2:
            f[j, g - 1] = 3 * f[j, g] - 3 * f[j, g + 1] + f[j, g + 2]
            f[j, g - 2] = 3 * f[j, g - 1] - 3 * f[j, g] + f[j, g + 1]
            f[j, n] = 3 * f[j, n - 1] - 3 * f[j, n - 2] + f[j, n - 3]
            f[j, n + 1] = 3 * f[j, n] - 3 * f[j, n - 1] + f[j, n - 2]
        else:
            for k in range(1, g + 1):
                i = g - k
                f[j, i] = (5 * f[j, i + 1] - 10 * f[j, i + 2] + 10 * f[j, i + 3]
                           - 5 * f[j, i + 4] + f[j, i + 5])
            for k in range(1, g + 1):
                i = n + k - 1
                f[j, i] = (5 * f[j, i - 1] - 10 * f[j, i - 2] + 10 * f[j, i - 3]
                           - 5 * f[j, i - 4] + f[j, i - 5])
    # angular pole reflection (fd only; gm = 0 for spectral)
    nn = Nmu + gm
    NR = f.shape[1]
    for k in range(gm):
        for i in range(NR):
            f[gm - 1 - k, i] = parity * f[gm + k, i]
            f[nn + k, i] = parity * f[nn - 1 - k, i]


@njit(cache=True, fastmath=True)
def _fx_center(f, j, i, order, dx):
    if order == 2:
        return (f[j, i + 1] - f[j, i - 1]) / (2.0 * dx)
    return (-f[j, i + 2] + 8 * f[j, i + 1] - 8 * f[j, i - 1] + f[j, i - 2]) / (12.0 * dx)


@njit(cache=True, fastmath=True)
def _fxx_center(f, j, i, order, dx):
    if order == 2:
        return (f[j, i + 1] - 2 * f[j, i] + f[j, i - 1]) / (dx * dx)
    return (-f[j, i + 2] + 16 * f[j, i + 1] - 30 * f[j, i] + 16 * f[j, i - 1]
            - f[j, i - 2]) / (12.0 * dx * dx)


@njit(cache=True, fastmath=True)
def _fx_forward(f, j, i, order, dx):
    if order == 2:
        return (-3 * f[j, i] + 4 * f[j, i + 1] - f[j, i + 2]) / (2.0 * dx)
    return (-25 * f[j, i] + 48 * f[j, i + 1] - 36 * f[j, i + 2]
            + 16 * f[j, i + 3] - 3 * f[j, i + 4]) / (12.0 * dx)


@njit(cache=True, fastmath=True)
def _fxx_forward(f, j, i, order, dx):
    if order == 2:
        return (2 * f[j, i] - 5 * f[j, i + 1] + 4 * f[j, i + 2] - f[j, i + 3]) / (dx * dx)
    return (45 * f[j, i] - 154 * f[j, i + 1] + 214 * f[j, i + 2]
            - 156 * f[j, i + 3] + 61 * f[j, i + 4] - 10 * f[j, i + 5]) / (12.0 * dx * dx)


@njit(cache=True, fastmath=True)
def _ko_r(f, j, i, order, eps, dx):
    if order == 2:
        return -(eps / 16.0) * (f[j, i - 2] - 4 * f[j, i - 1] + 6 * f[j, i]
                                - 4 * f[j, i + 1] + f[j, i + 2]) / dx
    return (eps / 64.0) * (f[j, i - 3] - 6 * f[j, i - 2] + 15 * f[j, i - 1]
                           - 20 * f[j, i] + 15 * f[j, i + 1] - 6 * f[j, i + 2]
                           + f[j, i + 3]) / dx


@njit(cache=True, fastmath=True)
def _modal_apply(Mat, F, out, Nmu, NR):
    """out[j, :] = sum_k Mat[j, k] F[k, :], contiguous in the inner loop."""
    for j in range(Nmu):
        for i in range(NR):
            out[j, i] = 0.0
        for k in range(Nmu):
            c = Mat[j, k]
            for i in range(NR):
                out[j, i] += c * F[k, i]


@njit(cache=True, fastmath=True)
def _regular_o4_spectral(P, Q, dpsi, dv, Abuf, Fpbuf, Fvbuf,
                         Delta_r, Cr_r, invA, B_r, Cv_r, Cv_mu,
                         inv_drdx, ratio, Nmu, lo, hi, dx, eps, use_filter):
    """Same arithmetic as rhs_kernel on regular columns, order 4, spectral
    mu, written without per-point branches so the loop vectorizes."""
    c1 = 1.0 / (12.0 * dx)
    c2 = 1.0 / (12.0 * dx * dx)
    ck = (eps / 64.0) / dx
    for j in range(Nmu):
        cvm = Cv_mu[j]
        for i in range(lo, hi):
            pm2 = P[j, i - 2]; pm1 = P[j, i - 1]; p0 = P[j, i]
            pp1 = P[j, i + 1]; pp2 = P[j, i + 2]
            qm2 = Q[j, i - 2]; qm1 = Q[j, i - 1]; q0 = Q[j, i]
            qp1 = Q[j, i + 1]; qp2 = Q[j, i + 2]
            fx = (-pp2 + 8.0 * pp1 - 8.0 * pm1 + pm2) * c1
            fxx = (-pp2 + 16.0 * pp1 - 30.0 * p0 + 16.0 * pm1 - pm2) * c2
            vx = (-qp2 + 8.0 * qp1 - 8.0 * qm1 + qm2) * c1
            idr = inv_drdx[i]
            psi_r = fx * idr
            psi_rr = (fxx - ratio[i] * fx) * (idr * idr)
            v_r = vx * idr
            L = Delta_r[i] * psi_rr + Cr_r[i] * psi_r + Abuf[j, i]
            a_p = q0
            a_v = invA[j, i] * (L + B_r[i] * v_r + (Cv_r[i] + cvm) * q0)
            if eps > 0.0:
                a_p += ck * (P[j, i - 3] - 6.0 * pm2 + 15.0 * pm1 - 20.0 * p0
                             + 15.0 * pp1 - 6.0 * pp2 + P[j, i + 3])
                a_v += ck * (Q[j, i - 3] - 6.0 * qm2 + 15.0 * qm1 - 20.0 * q0
                             + 15.0 * qp1 - 6.0 * qp2 + Q[j, i + 3])
            if use_filter:
                a_p += Fpbuf[j, i]
                a_v += Fvbuf[j, i]
            dpsi[j, i] = a_p
            dv[j, i] = a_v


@njit(cache=True, fastmath=True)
def rhs_kernel(psi, v, P, Q, dpsi, dv, Abuf, Fpbuf, Fvbuf,
               Delta_r, Cr_r, invA, B_r, Cv_r, Cv_mu, V_mu,
               inv_drdx, ratio,
               g, gm, Nr, Nmu, order, dx, parity,
               spectral, ang_matrix, filt_matrix, use_filter,
               mu, dmu,
               one_sided, i_exc, n_exc, eps, r_out):
    NM, NR = psi.shape
    P[:, :] = psi
    Q[:, :] = v
    _fill_ghosts(P, g, gm, Nr, Nmu, order, parity)
    _fill_ghosts(Q, g, gm, Nr, Nmu, order, parity)

    dpsi[:, :] = 0.0
    dv[:, :] = 0.0
    if spectral:
        _modal_apply(ang_matrix, P, Abuf, Nmu, NR)
        if use_filter:
            _modal_apply(filt_matrix, P, Fpbuf, Nmu, NR)
            _modal_apply(filt_matrix, Q, Fvbuf, Nmu, NR)
    n_out = g + Nr - 1
    ko_lo = i_exc
    ko_hi = i_exc + n_exc + 1        # masked KO columns [ko_lo, ko_hi)

    # Regular columns [lo, hi): centered stencils, unmasked KO, not the
    # Sommerfeld column. For order 4 with the spectral angular grid (the
    # production setting) they go through a branch-free loop.
    fast = (order == 4) and spectral
    lo = max(g, ko_hi) if one_sided else g
    hi = n_out
    if fast:
        _regular_o4_spectral(P, Q, dpsi, dv, Abuf, Fpbuf, Fvbuf,
                             Delta_r, Cr_r, invA, B_r, Cv_r, Cv_mu,
                             inv_drdx, ratio, Nmu, lo, hi, dx, eps, use_filter)

    for j in range(gm, gm + Nmu):
        for i in range(g, g + Nr):
            if fast and i >= lo and i < hi:
                continue
            exc = one_sided and (i >= i_exc) and (i < i_exc + n_exc)
            if exc:
                fx = _fx_forward(P, j, i, order, dx)
                fxx = _fxx_forward(P, j, i, order, dx)
                vx = _fx_forward(Q, j, i, order, dx)
            else:
                fx = _fx_center(P, j, i, order, dx)
                fxx = _fxx_center(P, j, i, order, dx)
                vx = _fx_center(Q, j, i, order, dx)
            idr = inv_drdx[i]
            psi_r = fx * idr
            psi_rr = (fxx - ratio[i] * fx) * (idr * idr)
            v_r = vx * idr

            if spectral:
                ang = Abuf[j, i]
            else:
                mf_p = mu[j] + 0.5 * dmu
                mf_m = mu[j - 1] + 0.5 * dmu
                Fp = (1.0 - mf_p * mf_p) * (P[j + 1, i] - P[j, i]) / dmu
                Fm = (1.0 - mf_m * mf_m) * (P[j, i] - P[j - 1, i]) / dmu
                ang = (Fp - Fm) / dmu - V_mu[j] * P[j, i]

            L = Delta_r[i] * psi_rr + Cr_r[i] * psi_r + ang
            if i == n_out:
                a_p = -(psi_r + P[j, i] / r_out)
                a_v = -(v_r + Q[j, i] / r_out)
            else:
                a_p = Q[j, i]
                a_v = invA[j, i] * (L + B_r[i] * v_r + (Cv_r[i] + Cv_mu[j]) * Q[j, i])

            if eps > 0.0:
                if not (one_sided and i >= ko_lo and i < ko_hi):
                    a_p += _ko_r(P, j, i, order, eps, dx)
                    a_v += _ko_r(Q, j, i, order, eps, dx)
                if not spectral:
                    a_p += -(eps / 16.0) * (P[j - 2, i] - 4 * P[j - 1, i] + 6 * P[j, i]
                                            - 4 * P[j + 1, i] + P[j + 2, i]) / dmu
                    a_v += -(eps / 16.0) * (Q[j - 2, i] - 4 * Q[j - 1, i] + 6 * Q[j, i]
                                            - 4 * Q[j + 1, i] + Q[j + 2, i]) / dmu
            if spectral and use_filter:
                a_p += Fpbuf[j, i]
                a_v += Fvbuf[j, i]
            dpsi[j, i] = a_p
            dv[j, i] = a_v


@njit(cache=True, fastmath=True)
def rk4_combine(y, k1, k2, k3, k4, dt):
    """y += dt/6 (k1 + 2 k2 + 2 k3 + k4), in place."""
    NM, NR = y.shape
    c = dt / 6.0
    for j in range(NM):
        for i in range(NR):
            y[j, i] += c * (k1[j, i] + 2.0 * k2[j, i] + 2.0 * k3[j, i] + k4[j, i])


@njit(cache=True, fastmath=True)
def axpy_into(out, y, k, a):
    """out = y + a k."""
    NM, NR = y.shape
    for j in range(NM):
        for i in range(NR):
            out[j, i] = y[j, i] + a * k[j, i]
