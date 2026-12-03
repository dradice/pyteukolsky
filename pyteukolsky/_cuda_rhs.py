"""
CUDA backend (numba.cuda) for TeukolskyRHS / Evolution (backend="cuda").

Same arithmetic as _numba_rhs.rhs_kernel, one thread per interior point.
Every RK4 stage runs `_ghosts` and `_point`; spectral grids also run
`_modal` between them:

  _ghosts   fill the radial ghost columns (interior rows) and the angular
            ghost rows (interior columns) of the stage input, in place.
            Interior stencils use neighbours along one axis at a time, so
            the corner ghost cells can be left untouched.
  _modal    spectral angular grid only: the angular operator and the filter
            applied to the stage input, one thread per point.
  _point    the right-hand side at one point (`_point_rhs`); it also writes
            the next stage input Y = y + c k and accumulates the RK4 sum, so
            no separate axpy kernels are needed.

Evolution.advance copies the state to the GPU once per call and returns it
to the host after the requested steps.

The kernels assume ghost >= 2 (order 2) or >= 3 (order 4); TeukolskyRHS
rejects narrower ghost widths for this backend.
"""

import math
import numpy as np
from numba import cuda

THREADS_PER_BLOCK = 128

# What _point does with the RK4 accumulator (sum of weighted stage slopes).
NO_SUM = 0        # leave it alone
START_SUM = 1     # accumulator = y + weight k
ADD_TO_SUM = 2    # accumulator += weight k
FINISH_STEP = 3   # y = accumulator + weight k  (end of the RK4 step)


@cuda.jit(device=True, inline=True)
def _fx_center(f, j, i, order, first_derivative_scale):
    if order == 2:
        return (f[j, i + 1] - f[j, i - 1]) * first_derivative_scale
    return (-f[j, i + 2] + 8 * f[j, i + 1] - 8 * f[j, i - 1]
            + f[j, i - 2]) * first_derivative_scale


@cuda.jit(device=True, inline=True)
def _fxx_center(f, j, i, order, second_derivative_scale):
    if order == 2:
        return (f[j, i + 1] - 2 * f[j, i] + f[j, i - 1]) * second_derivative_scale
    return (-f[j, i + 2] + 16 * f[j, i + 1] - 30 * f[j, i] + 16 * f[j, i - 1]
            - f[j, i - 2]) * second_derivative_scale


@cuda.jit(device=True, inline=True)
def _fx_forward(f, j, i, order, first_derivative_scale):
    if order == 2:
        return (-3 * f[j, i] + 4 * f[j, i + 1] - f[j, i + 2]) * first_derivative_scale
    return (-25 * f[j, i] + 48 * f[j, i + 1] - 36 * f[j, i + 2]
            + 16 * f[j, i + 3] - 3 * f[j, i + 4]) * first_derivative_scale


@cuda.jit(device=True, inline=True)
def _fxx_forward(f, j, i, order, second_derivative_scale):
    if order == 2:
        return (2 * f[j, i] - 5 * f[j, i + 1] + 4 * f[j, i + 2]
                - f[j, i + 3]) * second_derivative_scale
    return (45 * f[j, i] - 154 * f[j, i + 1] + 214 * f[j, i + 2]
            - 156 * f[j, i + 3] + 61 * f[j, i + 4] - 10 * f[j, i + 5]) * second_derivative_scale


@cuda.jit(device=True, inline=True)
def _ko_r(f, j, i, order, dissipation_scale):
    if order == 2:
        return -dissipation_scale * (f[j, i - 2] - 4 * f[j, i - 1] + 6 * f[j, i]
                                     - 4 * f[j, i + 1] + f[j, i + 2])
    return dissipation_scale * (f[j, i - 3] - 6 * f[j, i - 2] + 15 * f[j, i - 1]
                                - 20 * f[j, i] + 15 * f[j, i + 1] - 6 * f[j, i + 2]
                                + f[j, i + 3])


@cuda.jit(device=True, inline=True)
def _ko_mu(f, j, i, dissipation_scale):
    return -dissipation_scale * (f[j - 2, i] - 4 * f[j - 1, i] + 6 * f[j, i]
                                 - 4 * f[j + 1, i] + f[j + 2, i])


@cuda.jit(device=True)
def _fill_radial_ghosts(field, row, ghost_width, radial_stop, order):
    """Extrapolate the radial ghost columns of one row; radial_stop is the
    first outer ghost column."""
    if order == 2:
        g, n = ghost_width, radial_stop
        field[row, g - 1] = 3 * field[row, g] - 3 * field[row, g + 1] + field[row, g + 2]
        field[row, g - 2] = 3 * field[row, g - 1] - 3 * field[row, g] + field[row, g + 1]
        field[row, n] = 3 * field[row, n - 1] - 3 * field[row, n - 2] + field[row, n - 3]
        field[row, n + 1] = 3 * field[row, n] - 3 * field[row, n - 1] + field[row, n - 2]
    else:
        for k in range(1, ghost_width + 1):
            i = ghost_width - k
            field[row, i] = (5 * field[row, i + 1] - 10 * field[row, i + 2]
                             + 10 * field[row, i + 3] - 5 * field[row, i + 4]
                             + field[row, i + 5])
        for k in range(1, ghost_width + 1):
            i = radial_stop + k - 1
            field[row, i] = (5 * field[row, i - 1] - 10 * field[row, i - 2]
                             + 10 * field[row, i - 3] - 5 * field[row, i - 4]
                             + field[row, i - 5])


@cuda.jit
def _ghosts(P, Q, ghost_width, angular_ghost_width, Nr, Nmu, order, parity):
    thread_index = cuda.grid(1)
    if thread_index < Nmu:
        # radial ghosts of one interior row
        row = angular_ghost_width + thread_index
        _fill_radial_ghosts(P, row, ghost_width, Nr + ghost_width, order)
        _fill_radial_ghosts(Q, row, ghost_width, Nr + ghost_width, order)
    elif thread_index < Nmu + Nr and angular_ghost_width > 0:
        # angular ghosts of one interior column (pole reflection)
        column = ghost_width + (thread_index - Nmu)
        angular_stop = Nmu + angular_ghost_width     # first northern ghost row
        for k in range(angular_ghost_width):
            south, south_mirror = angular_ghost_width - 1 - k, angular_ghost_width + k
            north, north_mirror = angular_stop + k, angular_stop - 1 - k
            P[south, column] = parity * P[south_mirror, column]
            P[north, column] = parity * P[north_mirror, column]
            Q[south, column] = parity * Q[south_mirror, column]
            Q[north, column] = parity * Q[north_mirror, column]


@cuda.jit
def _modal(angular_matrix, filter_matrix, use_filter, P, Q,
           angular_out, filtered_psi_out, filtered_v_out, Nmu, ghost_width, Nr):
    column = ghost_width + cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    row = cuda.blockIdx.y
    if column >= ghost_width + Nr or row >= Nmu:
        return
    angular_sum = 0j
    for k in range(Nmu):
        angular_sum += angular_matrix[row, k] * P[k, column]
    angular_out[row, column] = angular_sum
    if use_filter:
        filtered_psi_sum = 0j
        filtered_v_sum = 0j
        for k in range(Nmu):
            filter_weight = filter_matrix[row, k]
            filtered_psi_sum += filter_weight * P[k, column]
            filtered_v_sum += filter_weight * Q[k, column]
        filtered_psi_out[row, column] = filtered_psi_sum
        filtered_v_out[row, column] = filtered_v_sum


@cuda.jit(device=True, inline=True)
def _point_rhs(P, Q, angular_buffer, filtered_psi, filtered_v,
               Delta_r, Cr_r, invA, B_r, Cv_r, Cv_mu, V_mu, inv_drdx, ratio,
               mu, dmu, ghost_width, Nr, order, dx, spectral, use_filter,
               one_sided, i_exc, n_exc, eps, r_out, j, i):
    """(d_t psi, d_t v) at padded index (j, i)."""
    if order == 2:
        first_derivative_scale = 1.0 / (2.0 * dx)
        second_derivative_scale = 1.0 / (dx * dx)
    else:
        first_derivative_scale = 1.0 / (12.0 * dx)
        second_derivative_scale = 1.0 / (12.0 * dx * dx)
    if one_sided and i >= i_exc and i < i_exc + n_exc:
        psi_x = _fx_forward(P, j, i, order, first_derivative_scale)
        psi_xx = _fxx_forward(P, j, i, order, second_derivative_scale)
        v_x = _fx_forward(Q, j, i, order, first_derivative_scale)
    else:
        psi_x = _fx_center(P, j, i, order, first_derivative_scale)
        psi_xx = _fxx_center(P, j, i, order, second_derivative_scale)
        v_x = _fx_center(Q, j, i, order, first_derivative_scale)
    inverse_drdx = inv_drdx[i]
    psi_r = psi_x * inverse_drdx
    psi_rr = (psi_xx - ratio[i] * psi_x) * (inverse_drdx * inverse_drdx)
    v_r = v_x * inverse_drdx
    if spectral:
        angular_term = angular_buffer[j, i]
    else:
        upper_face = mu[j] + 0.5 * dmu
        lower_face = mu[j - 1] + 0.5 * dmu
        upper_flux = (1.0 - upper_face * upper_face) * (P[j + 1, i] - P[j, i]) / dmu
        lower_flux = (1.0 - lower_face * lower_face) * (P[j, i] - P[j - 1, i]) / dmu
        angular_term = (upper_flux - lower_flux) / dmu - V_mu[j] * P[j, i]
    L = Delta_r[i] * psi_rr + Cr_r[i] * psi_r + angular_term
    if i == ghost_width + Nr - 1:
        # Sommerfeld outgoing boundary at the outermost interior column
        dpsi_dt = -(psi_r + P[j, i] / r_out)
        dv_dt = -(v_r + Q[j, i] / r_out)
    else:
        dpsi_dt = Q[j, i]
        dv_dt = invA[j, i] * (L + B_r[i] * v_r + (Cv_r[i] + Cv_mu[j]) * Q[j, i])
    if eps > 0.0:
        masked_ko_stop = i_exc + n_exc + 1
        if not (one_sided and i >= i_exc and i < masked_ko_stop):
            if order == 2:
                radial_scale = (eps / 16.0) / dx
            else:
                radial_scale = (eps / 64.0) / dx
            dpsi_dt += _ko_r(P, j, i, order, radial_scale)
            dv_dt += _ko_r(Q, j, i, order, radial_scale)
        if not spectral:
            angular_scale = (eps / 16.0) / dmu
            dpsi_dt += _ko_mu(P, j, i, angular_scale)
            dv_dt += _ko_mu(Q, j, i, angular_scale)
    if spectral and use_filter:
        dpsi_dt += filtered_psi[j, i]
        dv_dt += filtered_v[j, i]
    return dpsi_dt, dv_dt


@cuda.jit
def _point(P, Q, angular_buffer, filtered_psi, filtered_v,
           Delta_r, Cr_r, invA, B_r, Cv_r, Cv_mu, V_mu, inv_drdx, ratio,
           mu, dmu, ghost_width, angular_ghost_width, Nr, Nmu, order, dx,
           spectral, use_filter, one_sided, i_exc, n_exc, eps, r_out,
           # outputs and RK4 bookkeeping
           slope_psi, slope_v, write_slope,
           y_psi, y_v, next_psi, next_v, next_weight, write_next,
           sum_psi, sum_v, sum_weight, sum_mode):
    """Right-hand side k at one point, then: k into slope_* (write_slope),
    next_* = y + next_weight k (write_next), and the RK4 accumulator update
    selected by sum_mode (NO_SUM, START_SUM, ADD_TO_SUM, FINISH_STEP)."""
    radial_offset = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    angular_offset = cuda.blockIdx.y
    if radial_offset >= Nr or angular_offset >= Nmu:
        return
    i = ghost_width + radial_offset
    j = angular_ghost_width + angular_offset
    k_psi, k_v = _point_rhs(P, Q, angular_buffer, filtered_psi, filtered_v,
                            Delta_r, Cr_r, invA, B_r, Cv_r, Cv_mu, V_mu, inv_drdx, ratio,
                            mu, dmu, ghost_width, Nr, order, dx, spectral, use_filter,
                            one_sided, i_exc, n_exc, eps, r_out, j, i)
    if write_slope:
        slope_psi[j, i] = k_psi
        slope_v[j, i] = k_v
    if write_next:
        next_psi[j, i] = y_psi[j, i] + next_weight * k_psi
        next_v[j, i] = y_v[j, i] + next_weight * k_v
    if sum_mode == START_SUM:
        sum_psi[j, i] = y_psi[j, i] + sum_weight * k_psi
        sum_v[j, i] = y_v[j, i] + sum_weight * k_v
    elif sum_mode == ADD_TO_SUM:
        sum_psi[j, i] += sum_weight * k_psi
        sum_v[j, i] += sum_weight * k_v
    elif sum_mode == FINISH_STEP:
        y_psi[j, i] = sum_psi[j, i] + sum_weight * k_psi
        y_v[j, i] = sum_v[j, i] + sum_weight * k_v


class CudaRHS:
    """Device copies of the coefficients and work buffers for one
    TeukolskyRHS; launches the kernels."""

    def __init__(self, eq):
        grid = eq.grid
        self.eq, self.grid = eq, grid
        to_device = cuda.to_device
        self.coefficients = tuple(to_device(values) for values in eq._factored_coefficients())
        self.inv_drdx = to_device(np.ascontiguousarray(1.0 / grid.drdx, dtype=float))
        self.ratio = to_device(np.ascontiguousarray(grid.d2rdx2 / grid.drdx, dtype=float))
        self.mu = to_device(np.ascontiguousarray(grid._mu, dtype=float))
        self.dmu = float(grid.dmu) if grid.angular_mode == "fd" else 0.0
        unused_matrix = np.zeros((1, 1), dtype=complex)
        self.spectral = bool(eq.spectral_mu)
        self.use_filter = bool(self.spectral and eq.filter_matrix is not None)
        self.angular_matrix = to_device(np.ascontiguousarray(eq.ang_matrix)
                                        if self.spectral else unused_matrix)
        self.filter_matrix = to_device(np.ascontiguousarray(eq.filter_matrix)
                                       if self.use_filter else unused_matrix)
        self.buffers = {name: cuda.device_array(grid.shape, dtype=np.complex128)
                        for name in ("angular", "filtered_psi", "filtered_v",
                                     "stage_a_psi", "stage_a_v", "stage_b_psi", "stage_b_v",
                                     "sum_psi", "sum_v")}
        self.r_out = float(grid.r[grid.ghost + grid.Nr - 1])
        n_ghost_threads = grid.Nmu + grid.Nr
        self.ghost_launch = (math.ceil(n_ghost_threads / THREADS_PER_BLOCK), THREADS_PER_BLOCK)
        self.point_launch = ((math.ceil(grid.Nr / THREADS_PER_BLOCK), grid.Nmu),
                             (THREADS_PER_BLOCK, 1))

    def _stage(self, P, Q, y_psi, y_v, *, slope_psi=None, slope_v=None,
               next_psi=None, next_v=None, next_weight=0.0,
               sum_weight=0.0, sum_mode=NO_SUM):
        """One right-hand-side evaluation on the stage input (P, Q) with the
        bookkeeping described in _point. Unused outputs default to y."""
        grid, eq, buffers = self.grid, self.eq, self.buffers
        write_slope = slope_psi is not None
        write_next = next_psi is not None
        if not write_slope:
            slope_psi, slope_v = y_psi, y_v
        if not write_next:
            next_psi, next_v = y_psi, y_v
        _ghosts[self.ghost_launch](P, Q, grid.ghost, grid.ghost_mu, grid.Nr, grid.Nmu,
                                   grid.order, float(eq.parity))
        if self.spectral:
            _modal[self.point_launch](self.angular_matrix, self.filter_matrix,
                                      self.use_filter, P, Q, buffers["angular"],
                                      buffers["filtered_psi"], buffers["filtered_v"],
                                      grid.Nmu, grid.ghost, grid.Nr)
        _point[self.point_launch](
            P, Q, buffers["angular"], buffers["filtered_psi"], buffers["filtered_v"],
            *self.coefficients, self.inv_drdx, self.ratio,
            self.mu, self.dmu, grid.ghost, grid.ghost_mu, grid.Nr, grid.Nmu, grid.order,
            float(grid.dx), self.spectral, self.use_filter,
            bool(eq.one_sided_horizon), int(eq.i_exc), int(eq._n_excision_cols),
            float(eq.dissipation), self.r_out,
            slope_psi, slope_v, write_slope,
            y_psi, y_v, next_psi, next_v, next_weight, write_next,
            buffers["sum_psi"], buffers["sum_v"], sum_weight, sum_mode)

    def rhs(self, psi, v):
        """Host in, host out (for tests and TeukolskyRHS.rhs)."""
        P = cuda.to_device(np.ascontiguousarray(psi, dtype=complex))
        Q = cuda.to_device(np.ascontiguousarray(v, dtype=complex))
        slope_psi = cuda.to_device(np.zeros(self.grid.shape, dtype=complex))
        slope_v = cuda.to_device(np.zeros(self.grid.shape, dtype=complex))
        self._stage(P, Q, P, Q, slope_psi=slope_psi, slope_v=slope_v)
        return slope_psi.copy_to_host(), slope_v.copy_to_host()

    def rk4_steps(self, y_psi, y_v, n_steps, dt):
        """n_steps RK4 steps on the device state (y_psi, y_v), in place."""
        buffers = self.buffers
        stage_a = (buffers["stage_a_psi"], buffers["stage_a_v"])
        stage_b = (buffers["stage_b_psi"], buffers["stage_b_v"])
        half_dt, sixth_dt = 0.5 * dt, dt / 6.0
        for _ in range(n_steps):
            # k1 from y: stage_a = y + dt/2 k1, sum = y + dt/6 k1
            self._stage(y_psi, y_v, y_psi, y_v, next_psi=stage_a[0], next_v=stage_a[1],
                        next_weight=half_dt, sum_weight=sixth_dt, sum_mode=START_SUM)
            # k2 from stage_a: stage_b = y + dt/2 k2, sum += dt/3 k2
            self._stage(*stage_a, y_psi, y_v, next_psi=stage_b[0], next_v=stage_b[1],
                        next_weight=half_dt, sum_weight=2 * sixth_dt, sum_mode=ADD_TO_SUM)
            # k3 from stage_b: stage_a = y + dt k3, sum += dt/3 k3
            self._stage(*stage_b, y_psi, y_v, next_psi=stage_a[0], next_v=stage_a[1],
                        next_weight=dt, sum_weight=2 * sixth_dt, sum_mode=ADD_TO_SUM)
            # k4 from stage_a: y = sum + dt/6 k4
            self._stage(*stage_a, y_psi, y_v, sum_weight=sixth_dt, sum_mode=FINISH_STEP)
