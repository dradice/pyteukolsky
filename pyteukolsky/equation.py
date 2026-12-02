"""
TeukolskyRHS: precomputed coefficients and right-hand side for the
Teukolsky mode equation in Kerr-Schild ingoing coordinates.

First-order-in-time reduction: evolves the pair (psi, v) where v = d_t psi.

Time derivatives (README §1.1, check_equations.py MODE / CHECK 3):
    d_t psi = v
    d_t v   = invA * (L[psi] + B * dr(v) + Cv * v)

where
    L[psi] = Delta * drr(psi) + Cr * dr(psi) + angular(psi) - V * psi
    A  = Sigma + 2*M*r,   Sigma = r^2 + a^2*mu^2
    Cv = 4r + 4i*a*mu + 6M
    Cr = 2i*a*m + 6r - 6M
    B  = 4*M*r
    V  = (2*mu - m)^2 / (1 - mu^2) - 2
"""

import numpy as np


class TeukolskyRHS:
    def __init__(self, grid, M, a, m, dissipation=0.0, one_sided_horizon=False,
                 angular_filter=0.0, angular_filter_order=16, backend="numpy"):
        """
        Parameters
        ----------
        grid        : Grid instance
        M           : black-hole mass
        a           : Kerr spin parameter (|a| < M)
        m           : azimuthal mode number (integer)
        dissipation : Kreiss-Oliger epsilon (default 0 = off)
        one_sided_horizon : if True, use a one-sided (outward) FD stencil at
            the first interior column outside r_+, so the exterior domain
            never reads ghost or inside-horizon interior data (real excision;
            see README "Inner (excision)"). Default False (opt-in).
        angular_filter : spectral angular grid only. Damping rate (1/M)
            applied to the highest basis function; basis function n is
            damped at rate angular_filter * (n / (Nmu - 1))**angular_filter_order.
            Replaces the Kreiss-Oliger term in mu. Default 0 (off).
        angular_filter_order : even exponent of that profile (default 16).
        backend : "numpy" (default, the reference implementation) or
            "numba" (one fused compiled kernel, pyteukolsky/_numba_rhs.py;
            same interior result to round-off, output ghost cells zero), or
            "cuda" (numba.cuda kernels, pyteukolsky/_cuda_rhs.py; the state
            stays on the GPU inside Evolution.advance).
        """
        self.grid = grid
        self.M = M
        self.a = a
        self.m = m
        self.dissipation = dissipation
        self.parity = (-1) ** m
        self.angular_filter = angular_filter
        self.angular_filter_order = angular_filter_order

        self.spectral_mu = (grid.angular_mode == "spectral")
        if self.spectral_mu:
            if grid.m != m:
                raise ValueError(f"grid was built for m={grid.m}, equation has m={m}")
            if grid.spin != -2:
                raise ValueError("the mode equation is for spin -2")
            # d/dmu[(1-mu^2) d/dmu] - V acting on _{-2}Y_lm gives
            # -(l-2)(l+3) _{-2}Y_lm (V as below, for every m).
            ell = grid.ell
            self.ang_eig = -(ell - 2.0) * (ell + 3.0)
            self.ang_matrix = grid.modal_operator(self.ang_eig).astype(complex)
            n = np.arange(grid.Nmu)
            prof = (n / max(grid.Nmu - 1, 1)) ** angular_filter_order
            self.filter_matrix = (grid.modal_operator(-angular_filter * prof)
                                  .astype(complex) if angular_filter > 0 else None)

        R  = grid.R.astype(complex)
        MU = grid.MU.astype(complex)

        self.Sigma = R**2 + a**2 * MU**2
        self.Delta = R**2 - 2*M*R + a**2
        self.A     = self.Sigma + 2*M*R
        self.invA  = 1.0 / self.A
        self.Cv    = 4*R + 4j*a*MU + 6*M
        self.Cr    = 2j*a*m + 6*R - 6*M
        self.B     = 4*M*R
        # V = (2*mu - m)^2 / (1 - mu^2) - 2; ghost mu lie outside (-1,1) so
        # denominator is nonzero everywhere (no division by zero)
        self.V = (2*MU - m)**2 / (1 - MU**2) - 2

        self.one_sided_horizon = one_sided_horizon
        self.r_plus = M + np.sqrt(max(M**2 - a**2, 0.0))

        # Delta is mu-independent (r-only); Delta = (r-r_+)(r-r_-) is also
        # positive for r < r_- (inside the inner Cauchy horizon), so i_exc
        # is taken as the start of the *last* contiguous Delta>0 run (the
        # r > r_+ region), not the first Delta>0 column -- robust even if
        # rmin is set below r_-. Consistent with evolve.py's cfl_dt
        # Delta_eff masking.
        Delta_col = self.Delta[0, grid.ghost:grid.ghost + grid.Nr].real
        non_positive = np.flatnonzero(Delta_col <= 0)
        i0 = int(non_positive[-1]) + 1 if non_positive.size > 0 else 0
        n_good = grid.Nr - i0
        # drr_onesided needs i..i+3 in-bounds at order=2. At order=4 the
        # one-sided override widens to *two* columns (i_exc and i_exc+1,
        # since the centered 5-point stencils reach inward of i_exc from
        # i_exc+1 too), and drr_onesided at column i_exc+1 reads up to
        # (i_exc+1)+5 = i_exc+6,
        # so the minimum column count derives from grid.order rather than
        # being a single hardcoded number.
        MIN_GOOD_COLUMNS = 4 if grid.order == 2 else 7
        if n_good < MIN_GOOD_COLUMNS:
            raise ValueError(
                f"Only {n_good} interior column(s) have r > r_+ = "
                f"{self.r_plus:.4f}M (need >= {MIN_GOOD_COLUMNS} at "
                f"order={grid.order}); increase rmax/Nr or raise rmin."
            )
        self.i_exc = grid.ghost + i0
        # Number of columns overridden by the one-sided excision stencil:
        # 1 at order=2 (3-point stencil only reaches from i_exc itself),
        # 2 at order=4 (5-point centered stencils at i_exc+1 also reach
        # inward of i_exc).
        self._n_excision_cols = 1 if grid.order == 2 else 2

        if backend not in ("numpy", "numba", "cuda"):
            raise ValueError(f"backend must be 'numpy', 'numba' or 'cuda', got {backend!r}")
        self.backend = backend
        if backend == "numba":
            self._setup_numba()
        elif backend == "cuda":
            from ._cuda_rhs import CudaRHS
            self._cuda = CudaRHS(self)

    def _factored_coefficients(self):
        """(Delta_r, Cr_r, invA, B_r, Cv_r, Cv_mu, V_mu) for the compiled
        backends, checked against the 2D arrays of the numpy path."""
        g = self.grid
        c = lambda a: np.ascontiguousarray(a, dtype=complex)
        # Factored coefficients: Delta, Cr, B depend on r only, V on mu
        # only, Cv = (4r + 6M) + 4i a mu, and A = Sigma + 2Mr is real.
        R, MU = g.r, g._mu
        M, a, m = self.M, self.a, self.m
        Delta_r = R**2 - 2*M*R + a**2
        Cr_r = (2j*a*m + 6*R - 6*M).astype(complex)
        B_r = 4*M*R
        Cv_r = (4*R + 6*M).astype(complex)
        Cv_mu = (4j*a*MU).astype(complex)
        V_mu = (2*MU - m)**2 / (1 - MU**2) - 2
        invA = 1.0 / (R[None, :]**2 + a**2 * MU[:, None]**2 + 2*M*R[None, :])
        # the factored forms must equal the 2D arrays the numpy path uses
        assert np.allclose(Delta_r[None, :], self.Delta, rtol=1e-14, atol=0)
        assert np.allclose(Cr_r[None, :], self.Cr, rtol=1e-14, atol=1e-14)
        assert np.allclose(B_r[None, :], self.B, rtol=1e-14, atol=0)
        assert np.allclose(Cv_r[None, :] + Cv_mu[:, None], self.Cv, rtol=1e-14, atol=1e-14)
        assert np.allclose(V_mu[:, None], self.V, rtol=1e-14, atol=1e-14)
        assert np.allclose(invA, self.invA, rtol=1e-14, atol=0)
        f = lambda x: np.ascontiguousarray(x, dtype=float)
        return (f(Delta_r), c(Cr_r), f(invA), f(B_r), c(Cv_r), c(Cv_mu), f(V_mu))

    def _setup_numba(self):
        from . import _numba_rhs
        self._nb = _numba_rhs
        g = self.grid
        sh = g.shape
        self._P = np.zeros(sh, dtype=complex)
        self._Q = np.zeros(sh, dtype=complex)
        c = lambda a: np.ascontiguousarray(a, dtype=complex)
        self._nb_coef = self._factored_coefficients()
        self._nb_inv_drdx = np.ascontiguousarray(1.0 / g.drdx, dtype=float)
        self._A = np.zeros(sh, dtype=complex)
        self._Fp = np.zeros(sh, dtype=complex)
        self._Fv = np.zeros(sh, dtype=complex)
        self._nb_ratio = np.ascontiguousarray(g.d2rdx2 / g.drdx, dtype=float)
        if self.spectral_mu:
            self._nb_ang = c(self.ang_matrix)
            self._nb_filt = (c(self.filter_matrix) if self.filter_matrix is not None
                             else np.zeros((1, 1), dtype=complex))
            self._nb_dmu = 0.0
        else:
            self._nb_ang = np.zeros((1, 1), dtype=complex)
            self._nb_filt = np.zeros((1, 1), dtype=complex)
            self._nb_dmu = float(g.dmu)
        self._nb_mu = np.ascontiguousarray(g._mu, dtype=float)
        self._nb_r_out = float(g.r[g.ghost + g.Nr - 1])

    def rhs_into(self, psi, v, dpsi, dv):
        """numba backend: write (d_t psi, d_t v) into dpsi, dv."""
        g = self.grid
        D, Cr, invA, B, Cv_r, Cv_mu, V = self._nb_coef
        self._nb.rhs_kernel(
            psi, v, self._P, self._Q, dpsi, dv, self._A, self._Fp, self._Fv,
            D, Cr, invA, B, Cv_r, Cv_mu, V,
            self._nb_inv_drdx, self._nb_ratio,
            g.ghost, g.ghost_mu, g.Nr, g.Nmu, g.order, float(g.dx),
            float(self.parity),
            self.spectral_mu, self._nb_ang, self._nb_filt,
            self.spectral_mu and self.filter_matrix is not None,
            self._nb_mu, self._nb_dmu,
            bool(self.one_sided_horizon), int(self.i_exc),
            int(self._n_excision_cols), float(self.dissipation), self._nb_r_out)

    def rhs(self, psi, v):
        """Return (dpsi_dt, dv_dt) for state (psi, v).

        Parameters
        ----------
        psi, v : complex128 arrays of shape grid.shape

        Returns
        -------
        (dpsi_dt, dv_dt) : complex128 arrays of shape grid.shape
        """
        if self.backend == "cuda":
            return self._cuda.rhs(psi, v)
        if self.backend == "numba":
            dpsi = np.empty_like(psi, dtype=complex)
            dv = np.empty_like(v, dtype=complex)
            self.rhs_into(np.ascontiguousarray(psi, dtype=complex),
                          np.ascontiguousarray(v, dtype=complex), dpsi, dv)
            return dpsi, dv

        g = self.grid

        psi = psi.copy()
        v   = v.copy()

        g.fill_ghosts_r(psi)
        g.fill_ghosts_mu(psi, self.parity)
        g.fill_ghosts_r(v)
        g.fill_ghosts_mu(v, self.parity)

        psi_rr  = g.drr(psi)
        psi_r   = g.dr(psi)
        v_r     = g.dr(v)
        if self.spectral_mu:
            # whole angular part, angular(psi) - V psi, in one operator
            ang_psi = self.ang_matrix @ psi
        else:
            ang_psi = g.angular(psi) - self.V * psi

        if self.one_sided_horizon:
            # Override at i_exc (order=2) or i_exc and i_exc+1 (order=4) --
            # width derives from self._n_excision_cols, itself derived from
            # grid.order in __init__, so the order=2 path is untouched.
            for i in range(self.i_exc, self.i_exc + self._n_excision_cols):
                psi_r[:, i]  = g.dr_onesided(psi, i)
                psi_rr[:, i] = g.drr_onesided(psi, i)
                v_r[:, i]    = g.dr_onesided(v, i)

        L = self.Delta * psi_rr + self.Cr * psi_r + ang_psi

        dpsi_dt = v.copy()
        dv_dt   = self.invA * (L + self.B * v_r + self.Cv * v)

        # Sommerfeld outgoing BC at outer radial boundary:
        #   d_t psi = -d_r psi - psi/r  and  d_t v = -d_r v - v/r
        n_out = g.ghost + g.Nr - 1
        r_out = g.r[n_out]
        dpsi_dt[:, n_out] = -(psi_r[:, n_out] + psi[:, n_out] / r_out)
        dv_dt[:, n_out]   = -(v_r[:, n_out]   + v[:, n_out]   / r_out)

        if self.dissipation > 0:
            eps = self.dissipation
            Qp = g.ko_dissipation_r(psi, eps)
            Qv = g.ko_dissipation_r(v,   eps)
            if self.one_sided_horizon:
                # ko_dissipation_r has +/-2 reach at order=2 (mask 2 columns)
                # or +/-3 reach at order=4 (mask 3 columns); either way this
                # is the width whose stencil would otherwise read inward of
                # the excision boundary. Derived from grid.order via
                # self._n_excision_cols so the order=2 path is untouched.
                i = self.i_exc
                ko_width = self._n_excision_cols + 1
                Qp[:, i:i + ko_width] = 0.0
                Qv[:, i:i + ko_width] = 0.0
            dpsi_dt += Qp
            dv_dt   += Qv
            if not self.spectral_mu:
                dpsi_dt += g.ko_dissipation_mu(psi, eps)
                dv_dt   += g.ko_dissipation_mu(v,   eps)

        if self.spectral_mu and self.filter_matrix is not None:
            dpsi_dt += self.filter_matrix @ psi
            dv_dt   += self.filter_matrix @ v

        return dpsi_dt, dv_dt
