"""
Compiled Numba kernel for TeukolskyRHS.rhs (backend="numba").

Computes what the numpy code in equation.py computes. Arrays for the fields
with ghost cells and for the angular terms on the spectral grid are allocated
once and reused; all spatial terms are then added point by point in one loop
over the interior:

  1. copy (psi, v) into arrays with ghost cells and fill the ghost cells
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

The kernels assume ghost >= 2 (order 2) or >= 3 (order 4); TeukolskyRHS
rejects narrower ghost widths for this backend.

The numpy implementation is the reference; tests/test_numba_backend.py checks
that the two agree to round-off for every order / angular combination.
"""

import numpy as np
from numba import njit


@njit(cache=True, fastmath=True)
def _fill_ghosts(field, ghost_width, angular_ghost_width, Nr, Nmu, order, parity):
    padded_rows, padded_columns = field.shape
    radial_stop = Nr + ghost_width          # first outer ghost column
    for row in range(padded_rows):
        if order == 2:
            g = ghost_width
            field[row, g - 1] = 3 * field[row, g] - 3 * field[row, g + 1] + field[row, g + 2]
            field[row, g - 2] = 3 * field[row, g - 1] - 3 * field[row, g] + field[row, g + 1]
            n = radial_stop
            field[row, n] = 3 * field[row, n - 1] - 3 * field[row, n - 2] + field[row, n - 3]
            field[row, n + 1] = 3 * field[row, n] - 3 * field[row, n - 1] + field[row, n - 2]
        else:
            # degree-4 extrapolation, one ghost column at a time outward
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
    # angular pole reflection (fd only; the spectral grid has no angular ghosts)
    angular_stop = Nmu + angular_ghost_width   # first northern ghost row
    for k in range(angular_ghost_width):
        for column in range(padded_columns):
            field[angular_ghost_width - 1 - k, column] = (
                parity * field[angular_ghost_width + k, column])
            field[angular_stop + k, column] = parity * field[angular_stop - 1 - k, column]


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
def _angular_dissipation(field, row, column, scale):
    """Kreiss-Oliger 4th difference in mu (fd grid); scale = eps / (16 dmu)."""
    return -scale * (field[row - 2, column] - 4 * field[row - 1, column]
                     + 6 * field[row, column] - 4 * field[row + 1, column]
                     + field[row + 2, column])


@njit(cache=True, fastmath=True)
def _modal_apply(matrix, field, out, Nmu, padded_columns):
    """out[j, :] = sum_k matrix[j, k] field[k, :], contiguous in the inner loop."""
    for j in range(Nmu):
        for i in range(padded_columns):
            out[j, i] = 0.0
        for k in range(Nmu):
            matrix_entry = matrix[j, k]
            for i in range(padded_columns):
                out[j, i] += matrix_entry * field[k, i]


@njit(cache=True, fastmath=True)
def _prepare_rhs_buffers(psi, v, P, Q, dpsi, dv, angular_buffer, filtered_psi,
                         filtered_v, ghost_width, angular_ghost_width, Nr, Nmu,
                         order, parity, spectral, ang_matrix, filt_matrix, use_filter):
    """Copies P, Q of the state with their ghost cells filled, zeroed
    outputs, and, on the spectral grid, the angular operator and the angular
    filter applied to P and Q (matrix products over mu)."""
    padded_columns = psi.shape[1]
    P[:, :] = psi
    Q[:, :] = v
    _fill_ghosts(P, ghost_width, angular_ghost_width, Nr, Nmu, order, parity)
    _fill_ghosts(Q, ghost_width, angular_ghost_width, Nr, Nmu, order, parity)
    dpsi[:, :] = 0.0
    dv[:, :] = 0.0
    if spectral:
        _modal_apply(ang_matrix, P, angular_buffer, Nmu, padded_columns)
        if use_filter:
            _modal_apply(filt_matrix, P, filtered_psi, Nmu, padded_columns)
            _modal_apply(filt_matrix, Q, filtered_v, Nmu, padded_columns)


@njit(cache=True, fastmath=True)
def _regular_o4_spectral(P, Q, dpsi, dv, angular_buffer, filtered_psi, filtered_v,
                         Delta_r, Cr_r, invA, B_r, Cv_r, Cv_mu,
                         inv_drdx, ratio, Nmu, regular_start, regular_stop,
                         dx, eps, use_filter):
    """Same arithmetic as rhs_kernel, for order 4 with the spectral angular
    grid, on the columns away from both boundaries. Every point in this range
    uses the same centered fourth-order stencils and the same dissipation, so
    the loop has no branches and compiles to faster code."""
    first_derivative_scale = 1.0 / (12.0 * dx)
    second_derivative_scale = 1.0 / (12.0 * dx * dx)
    dissipation_scale = (eps / 64.0) / dx
    for j in range(Nmu):
        Cv_angular = Cv_mu[j]
        for i in range(regular_start, regular_stop):
            psi_left_2 = P[j, i - 2]
            psi_left_1 = P[j, i - 1]
            psi_center = P[j, i]
            psi_right_1 = P[j, i + 1]
            psi_right_2 = P[j, i + 2]
            v_left_2 = Q[j, i - 2]
            v_left_1 = Q[j, i - 1]
            v_center = Q[j, i]
            v_right_1 = Q[j, i + 1]
            v_right_2 = Q[j, i + 2]
            psi_x = (-psi_right_2 + 8.0 * psi_right_1 - 8.0 * psi_left_1
                     + psi_left_2) * first_derivative_scale
            psi_xx = (-psi_right_2 + 16.0 * psi_right_1 - 30.0 * psi_center
                      + 16.0 * psi_left_1 - psi_left_2) * second_derivative_scale
            v_x = (-v_right_2 + 8.0 * v_right_1 - 8.0 * v_left_1
                   + v_left_2) * first_derivative_scale
            inverse_drdx = inv_drdx[i]
            psi_r = psi_x * inverse_drdx
            psi_rr = (psi_xx - ratio[i] * psi_x) * (inverse_drdx * inverse_drdx)
            v_r = v_x * inverse_drdx
            L = Delta_r[i] * psi_rr + Cr_r[i] * psi_r + angular_buffer[j, i]
            dpsi_dt = v_center
            dv_dt = invA[j, i] * (L + B_r[i] * v_r + (Cv_r[i] + Cv_angular) * v_center)
            if eps > 0.0:
                dpsi_dt += dissipation_scale * (
                    P[j, i - 3] - 6.0 * psi_left_2 + 15.0 * psi_left_1 - 20.0 * psi_center
                    + 15.0 * psi_right_1 - 6.0 * psi_right_2 + P[j, i + 3])
                dv_dt += dissipation_scale * (
                    Q[j, i - 3] - 6.0 * v_left_2 + 15.0 * v_left_1 - 20.0 * v_center
                    + 15.0 * v_right_1 - 6.0 * v_right_2 + Q[j, i + 3])
            if use_filter:
                dpsi_dt += filtered_psi[j, i]
                dv_dt += filtered_v[j, i]
            dpsi[j, i] = dpsi_dt
            dv[j, i] = dv_dt


@njit(cache=True, fastmath=True)
def rhs_kernel(psi, v, P, Q, dpsi, dv, angular_buffer, filtered_psi, filtered_v,
               Delta_r, Cr_r, invA, B_r, Cv_r, Cv_mu, V_mu,
               inv_drdx, ratio,
               ghost_width, angular_ghost_width, Nr, Nmu, order, dx, parity,
               spectral, ang_matrix, filt_matrix, use_filter,
               mu, dmu,
               one_sided, i_exc, n_exc, eps, r_out):
    _prepare_rhs_buffers(psi, v, P, Q, dpsi, dv, angular_buffer, filtered_psi,
                         filtered_v, ghost_width, angular_ghost_width, Nr, Nmu,
                         order, parity, spectral, ang_matrix, filt_matrix, use_filter)
    outer_column = ghost_width + Nr - 1
    masked_ko_start = i_exc
    masked_ko_stop = i_exc + n_exc + 1        # columns [start, stop) next to the
                                              # excision boundary: no radial KO

    # Columns [regular_start, regular_stop) are away from both boundaries:
    # centered stencils, radial KO on, and not the outer (Sommerfeld) column.
    # For order 4 with the spectral angular grid, the setting used for runs,
    # they go through the separate loop _regular_o4_spectral.
    use_spectral_fourth_order = (order == 4) and spectral
    regular_start = max(ghost_width, masked_ko_stop) if one_sided else ghost_width
    regular_stop = outer_column
    if use_spectral_fourth_order:
        _regular_o4_spectral(P, Q, dpsi, dv, angular_buffer, filtered_psi, filtered_v,
                             Delta_r, Cr_r, invA, B_r, Cv_r, Cv_mu,
                             inv_drdx, ratio, Nmu, regular_start, regular_stop,
                             dx, eps, use_filter)
    angular_dissipation_scale = (eps / 16.0) / dmu if not spectral else 0.0

    for j in range(angular_ghost_width, angular_ghost_width + Nmu):
        for i in range(ghost_width, ghost_width + Nr):
            if use_spectral_fourth_order and regular_start <= i < regular_stop:
                continue
            on_excision_column = one_sided and (i_exc <= i < i_exc + n_exc)
            if on_excision_column:
                psi_x = _fx_forward(P, j, i, order, dx)
                psi_xx = _fxx_forward(P, j, i, order, dx)
                v_x = _fx_forward(Q, j, i, order, dx)
            else:
                psi_x = _fx_center(P, j, i, order, dx)
                psi_xx = _fxx_center(P, j, i, order, dx)
                v_x = _fx_center(Q, j, i, order, dx)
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
            if i == outer_column:
                dpsi_dt = -(psi_r + P[j, i] / r_out)
                dv_dt = -(v_r + Q[j, i] / r_out)
            else:
                dpsi_dt = Q[j, i]
                dv_dt = invA[j, i] * (L + B_r[i] * v_r + (Cv_r[i] + Cv_mu[j]) * Q[j, i])

            if eps > 0.0:
                if not (one_sided and masked_ko_start <= i < masked_ko_stop):
                    dpsi_dt += _ko_r(P, j, i, order, eps, dx)
                    dv_dt += _ko_r(Q, j, i, order, eps, dx)
                if not spectral:
                    dpsi_dt += _angular_dissipation(P, j, i, angular_dissipation_scale)
                    dv_dt += _angular_dissipation(Q, j, i, angular_dissipation_scale)
            if spectral and use_filter:
                dpsi_dt += filtered_psi[j, i]
                dv_dt += filtered_v[j, i]
            dpsi[j, i] = dpsi_dt
            dv[j, i] = dv_dt


@njit(cache=True, fastmath=True)
def rk4_combine(y, k1, k2, k3, k4, dt):
    """y += dt/6 (k1 + 2 k2 + 2 k3 + k4), in place."""
    rows, columns = y.shape
    sixth_dt = dt / 6.0
    for j in range(rows):
        for i in range(columns):
            y[j, i] += sixth_dt * (k1[j, i] + 2.0 * k2[j, i] + 2.0 * k3[j, i] + k4[j, i])


@njit(cache=True, fastmath=True)
def axpy_into(out, y, k, a):
    """out = y + a k."""
    rows, columns = y.shape
    for j in range(rows):
        for i in range(columns):
            out[j, i] = y[j, i] + a * k[j, i]
