"""
CUDA backend (numba.cuda) for TeukolskyRHS / Evolution (backend="cuda").

Same arithmetic as _numba_rhs.rhs_kernel, one thread per interior point.
Per RK4 stage three kernels run:

  _ghosts   fill the radial ghost columns (interior rows) and the angular
            ghost rows (interior columns) of the stage input, in place.
            Corner ghost cells are never read by any stencil at an interior
            point, so they are left alone.
  _modal    spectral angular grid only: A = ang_matrix @ P (and the filter
            terms), one thread per point.
  _point    the right-hand side at one point; it also writes the next stage
            input Y = y + c k and accumulates the RK4 sum, so no separate
            axpy kernels are needed.

The state lives on the device between steps (DeviceState); Evolution copies
it back to the host only when asked (Evolution.advance / step).
"""

import math
import numpy as np
from numba import cuda

TPB = 128


@cuda.jit(device=True, inline=True)
def _fx_center(f, j, i, order, c1):
    if order == 2:
        return (f[j, i + 1] - f[j, i - 1]) * c1
    return (-f[j, i + 2] + 8 * f[j, i + 1] - 8 * f[j, i - 1] + f[j, i - 2]) * c1


@cuda.jit(device=True, inline=True)
def _fxx_center(f, j, i, order, c2):
    if order == 2:
        return (f[j, i + 1] - 2 * f[j, i] + f[j, i - 1]) * c2
    return (-f[j, i + 2] + 16 * f[j, i + 1] - 30 * f[j, i] + 16 * f[j, i - 1]
            - f[j, i - 2]) * c2


@cuda.jit(device=True, inline=True)
def _fx_forward(f, j, i, order, c1):
    if order == 2:
        return (-3 * f[j, i] + 4 * f[j, i + 1] - f[j, i + 2]) * c1
    return (-25 * f[j, i] + 48 * f[j, i + 1] - 36 * f[j, i + 2]
            + 16 * f[j, i + 3] - 3 * f[j, i + 4]) * c1


@cuda.jit(device=True, inline=True)
def _fxx_forward(f, j, i, order, c2):
    if order == 2:
        return (2 * f[j, i] - 5 * f[j, i + 1] + 4 * f[j, i + 2] - f[j, i + 3]) * c2
    return (45 * f[j, i] - 154 * f[j, i + 1] + 214 * f[j, i + 2]
            - 156 * f[j, i + 3] + 61 * f[j, i + 4] - 10 * f[j, i + 5]) * c2


@cuda.jit(device=True, inline=True)
def _ko_r(f, j, i, order, ck):
    if order == 2:
        return -ck * (f[j, i - 2] - 4 * f[j, i - 1] + 6 * f[j, i]
                      - 4 * f[j, i + 1] + f[j, i + 2])
    return ck * (f[j, i - 3] - 6 * f[j, i - 2] + 15 * f[j, i - 1]
                 - 20 * f[j, i] + 15 * f[j, i + 1] - 6 * f[j, i + 2] + f[j, i + 3])


@cuda.jit(device=True)
def _fill_row(f, j, g, n, order):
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


@cuda.jit
def _ghosts(P, Q, g, gm, Nr, Nmu, order, parity):
    t = cuda.grid(1)
    if t < Nmu:
        # radial ghosts of interior row j
        _fill_row(P, gm + t, g, Nr + g, order)
        _fill_row(Q, gm + t, g, Nr + g, order)
    elif t < Nmu + Nr and gm > 0:
        # angular ghosts of interior column i
        i = g + (t - Nmu)
        nn = Nmu + gm
        for k in range(gm):
            P[gm - 1 - k, i] = parity * P[gm + k, i]
            P[nn + k, i] = parity * P[nn - 1 - k, i]
            Q[gm - 1 - k, i] = parity * Q[gm + k, i]
            Q[nn + k, i] = parity * Q[nn - 1 - k, i]


@cuda.jit
def _modal(Mang, Mfilt, use_filter, P, Q, A, Fp, Fv, Nmu, g, Nr):
    i = g + cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    j = cuda.blockIdx.y
    if i >= g + Nr or j >= Nmu:
        return
    s = 0j
    for k in range(Nmu):
        s += Mang[j, k] * P[k, i]
    A[j, i] = s
    if use_filter:
        sp = 0j
        sv = 0j
        for k in range(Nmu):
            c = Mfilt[j, k]
            sp += c * P[k, i]
            sv += c * Q[k, i]
        Fp[j, i] = sp
        Fv[j, i] = sv


@cuda.jit
def _point(P, Q, A, Fp, Fv,
           Delta_r, Cr_r, invA, B_r, Cv_r, Cv_mu, V_mu, inv_drdx, ratio,
           mu, dmu, g, gm, Nr, Nmu, order, dx, spectral, use_filter,
           one_sided, i_exc, n_exc, eps, r_out,
           # outputs / RK bookkeeping
           kp, kv, write_k,
           y_p, y_v, Yn_p, Yn_v, c_next, write_next,
           acc_p, acc_v, w_acc, acc_mode):
    """acc_mode: 0 none, 1 acc = y + w k, 2 acc += w k, 3 y = acc + w k."""
    ii = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    jj = cuda.blockIdx.y
    if ii >= Nr or jj >= Nmu:
        return
    i = g + ii
    j = gm + jj
    c1 = 1.0 / (2.0 * dx) if order == 2 else 1.0 / (12.0 * dx)
    c2 = 1.0 / (dx * dx) if order == 2 else 1.0 / (12.0 * dx * dx)
    exc = one_sided and i >= i_exc and i < i_exc + n_exc
    if exc:
        fx = _fx_forward(P, j, i, order, c1)
        fxx = _fxx_forward(P, j, i, order, c2)
        vx = _fx_forward(Q, j, i, order, c1)
    else:
        fx = _fx_center(P, j, i, order, c1)
        fxx = _fxx_center(P, j, i, order, c2)
        vx = _fx_center(Q, j, i, order, c1)
    idr = inv_drdx[i]
    psi_r = fx * idr
    psi_rr = (fxx - ratio[i] * fx) * (idr * idr)
    v_r = vx * idr
    if spectral:
        ang = A[j, i]
    else:
        mf_p = mu[j] + 0.5 * dmu
        mf_m = mu[j - 1] + 0.5 * dmu
        Fpl = (1.0 - mf_p * mf_p) * (P[j + 1, i] - P[j, i]) / dmu
        Fmi = (1.0 - mf_m * mf_m) * (P[j, i] - P[j - 1, i]) / dmu
        ang = (Fpl - Fmi) / dmu - V_mu[j] * P[j, i]
    L = Delta_r[i] * psi_rr + Cr_r[i] * psi_r + ang
    n_out = g + Nr - 1
    if i == n_out:
        a_p = -(psi_r + P[j, i] / r_out)
        a_v = -(v_r + Q[j, i] / r_out)
    else:
        a_p = Q[j, i]
        a_v = invA[j, i] * (L + B_r[i] * v_r + (Cv_r[i] + Cv_mu[j]) * Q[j, i])
    if eps > 0.0:
        ko_hi = i_exc + n_exc + 1
        if not (one_sided and i >= i_exc and i < ko_hi):
            ck = (eps / 16.0) / dx if order == 2 else (eps / 64.0) / dx
            a_p += _ko_r(P, j, i, order, ck)
            a_v += _ko_r(Q, j, i, order, ck)
        if not spectral:
            cm = (eps / 16.0) / dmu
            a_p += -cm * (P[j - 2, i] - 4 * P[j - 1, i] + 6 * P[j, i]
                          - 4 * P[j + 1, i] + P[j + 2, i])
            a_v += -cm * (Q[j - 2, i] - 4 * Q[j - 1, i] + 6 * Q[j, i]
                          - 4 * Q[j + 1, i] + Q[j + 2, i])
    if spectral and use_filter:
        a_p += Fp[j, i]
        a_v += Fv[j, i]

    if write_k:
        kp[j, i] = a_p
        kv[j, i] = a_v
    if write_next:
        Yn_p[j, i] = y_p[j, i] + c_next * a_p
        Yn_v[j, i] = y_v[j, i] + c_next * a_v
    if acc_mode == 1:
        acc_p[j, i] = y_p[j, i] + w_acc * a_p
        acc_v[j, i] = y_v[j, i] + w_acc * a_v
    elif acc_mode == 2:
        acc_p[j, i] += w_acc * a_p
        acc_v[j, i] += w_acc * a_v
    elif acc_mode == 3:
        y_p[j, i] = acc_p[j, i] + w_acc * a_p
        y_v[j, i] = acc_v[j, i] + w_acc * a_v


class CudaRHS:
    """Device-side copies of the coefficients and work buffers for one
    TeukolskyRHS; drives the kernels."""

    def __init__(self, eq):
        g = eq.grid
        self.eq, self.g = eq, g
        D, Cr, invA, B, Cv_r, Cv_mu, V = eq._factored_coefficients()
        to = cuda.to_device
        self.coef = tuple(to(np.ascontiguousarray(x)) for x in (D, Cr, invA, B, Cv_r, Cv_mu, V))
        self.inv_drdx = to(np.ascontiguousarray(1.0 / g.drdx, dtype=float))
        self.ratio = to(np.ascontiguousarray(g.d2rdx2 / g.drdx, dtype=float))
        self.mu = to(np.ascontiguousarray(g._mu, dtype=float))
        self.dmu = float(g.dmu) if g.angular_mode == "fd" else 0.0
        z11 = np.zeros((1, 1), dtype=complex)
        self.spectral = bool(eq.spectral_mu)
        self.use_filter = bool(self.spectral and eq.filter_matrix is not None)
        self.Mang = to(np.ascontiguousarray(eq.ang_matrix) if self.spectral else z11)
        self.Mfilt = to(np.ascontiguousarray(eq.filter_matrix) if self.use_filter else z11)
        sh = g.shape
        self.buf = {k: cuda.device_array(sh, dtype=np.complex128)
                    for k in ("A", "Fp", "Fv", "Y2p", "Y2v", "Y3p", "Y3v", "accp", "accv",
                              "kp", "kv")}
        self.r_out = float(g.r[g.ghost + g.Nr - 1])
        nthreads = g.Nmu + g.Nr
        self.ghost_cfg = (math.ceil(nthreads / TPB), TPB)
        self.pt_cfg = ((math.ceil(g.Nr / TPB), g.Nmu), (TPB, 1))

    def _stage(self, P, Q, kp, kv, write_k, y_p, y_v, Yn_p, Yn_v, c_next, write_next,
               w_acc, acc_mode):
        g, eq, b = self.g, self.eq, self.buf
        _ghosts[self.ghost_cfg](P, Q, g.ghost, g.ghost_mu, g.Nr, g.Nmu, g.order,
                                float(eq.parity))
        if self.spectral:
            _modal[self.pt_cfg](self.Mang, self.Mfilt, self.use_filter, P, Q,
                                b["A"], b["Fp"], b["Fv"], g.Nmu, g.ghost, g.Nr)
        D, Cr, invA, B, Cv_r, Cv_mu, V = self.coef
        _point[self.pt_cfg](P, Q, b["A"], b["Fp"], b["Fv"],
                            D, Cr, invA, B, Cv_r, Cv_mu, V, self.inv_drdx, self.ratio,
                            self.mu, self.dmu, g.ghost, g.ghost_mu, g.Nr, g.Nmu, g.order,
                            float(g.dx), self.spectral, self.use_filter,
                            bool(eq.one_sided_horizon), int(eq.i_exc),
                            int(eq._n_excision_cols), float(eq.dissipation), self.r_out,
                            kp, kv, write_k, y_p, y_v, Yn_p, Yn_v, c_next, write_next,
                            b["accp"], b["accv"], w_acc, acc_mode)

    def rhs(self, psi, v):
        """Host in, host out (for tests and TeukolskyRHS.rhs)."""
        P = cuda.to_device(np.ascontiguousarray(psi, dtype=complex))
        Q = cuda.to_device(np.ascontiguousarray(v, dtype=complex))
        kp = cuda.to_device(np.zeros(self.g.shape, dtype=complex))
        kv = cuda.to_device(np.zeros(self.g.shape, dtype=complex))
        self._stage(P, Q, kp, kv, True, P, Q, P, Q, 0.0, False, 0.0, 0)
        return kp.copy_to_host(), kv.copy_to_host()

    def rk4_steps(self, yp, yv, n, dt):
        """n RK4 steps on device state (yp, yv), in place."""
        b = self.buf
        kp, kv = b["kp"], b["kv"]
        h, s = 0.5 * dt, dt / 6.0
        for _ in range(n):
            # k1 from y: Y2 = y + dt/2 k1, acc = y + dt/6 k1
            self._stage(yp, yv, kp, kv, False, yp, yv, b["Y2p"], b["Y2v"], h, True, s, 1)
            # k2 from Y2: Y3 = y + dt/2 k2, acc += dt/3 k2
            self._stage(b["Y2p"], b["Y2v"], kp, kv, False, yp, yv, b["Y3p"], b["Y3v"],
                        h, True, 2 * s, 2)
            # k3 from Y3: Y4 = y + dt k3 (into Y2), acc += dt/3 k3
            self._stage(b["Y3p"], b["Y3v"], kp, kv, False, yp, yv, b["Y2p"], b["Y2v"],
                        dt, True, 2 * s, 2)
            # k4 from Y4: y = acc + dt/6 k4
            self._stage(b["Y2p"], b["Y2v"], kp, kv, False, yp, yv, yp, yv, 0.0, False, s, 3)
