"""
Grid: coordinates, finite-difference operators, and ghost-cell fills.

Radial coordinate: uniform x with one of two maps r(x).
  rmap="log" (default): r = M * exp(x), so drdx = d2rdx2 = r. The grid is
    geometric in r: fine near the horizon, coarse far away (cell r*dx).
  rmap="loguniform": x = ln(r/M) + r/r_transition, so
    drdx = r r_t / (r + r_t),  d2rdx2 = drdx * r_t^2 / (r + r_t)^2.
    Log-like (cell ~ r*dx) for r << r_t and uniform (cell ~ r_t*dx) for
    r >> r_t, so waves keep a fixed number of points per wavelength out to
    large radii.
Angular coordinate mu = cos(theta), one of two discretizations.
  angular="fd" (default): staggered uniform cells,
    mu_j = -1 + (j - 0.5) * dmu, j = 1..Nmu, 2nd-order flux-form operator,
    pole-reflection ghost rows.
  angular="spectral": Nmu Gauss-Jacobi nodes for the weight
    (1-mu)^alpha (1+mu)^beta with alpha = |m + s|, beta = |m - s| (s = -2).
    The basis is the spin-weighted harmonics _sY_lm, l = l_min .. l_min+Nmu-1,
    which are (1-mu)^(alpha/2) (1+mu)^(beta/2) P_n^(alpha,beta)(mu) up to
    normalization; quadrature on these nodes is exact for products of basis
    functions, so the modal transform and the l-projections are exact.
    There are no angular ghost rows (ghost_mu = 0).

Radial ghost width defaults to 2 cells per side for order=2 and 3 for
order=4 (opt-in radial finite differences); the finite-difference angular
grid uses the same width, the spectral angular grid none. The FD angular
operator (`angular`, `fill_ghosts_mu`, `ko_dissipation_mu`) is always 2nd
order regardless of `order`; only the radial stencils (`dr`, `drr`,
`dr_onesided`, `drr_onesided`, `fill_ghosts_r`, `ko_dissipation_r`)
branch on it.
"""

import numpy as np
from scipy.special import roots_jacobi

from .initialdata import jacobi_polynomial


def _r_of_x_loguniform(x, M, r_t):
    """Invert x = ln(r/M) + r/r_t for r (monotone in x).

    With y = r/r_t and z = x + ln(M/r_t): ln y + y = z. Newton on u = ln y,
    g(u) = u + e^u - z (convex, increasing), started to the right of the
    root, converges monotonically and never overflows. The iteration stops
    once the largest Newton update is at round-off relative to u.
    """
    max_iterations = 100
    relative_step_tolerance = 1e-15
    z = np.asarray(x, dtype=float) + np.log(M / r_t)
    u = np.where(z <= 1.0, z, np.log(np.maximum(z, 1.0)) + 1.0)
    for _ in range(max_iterations):
        exp_u = np.exp(u)
        newton_step = (u + exp_u - z) / (1.0 + exp_u)
        u = u - newton_step
        largest_u = max(1.0, float(np.max(np.abs(u))))
        if np.max(np.abs(newton_step)) < relative_step_tolerance * largest_u:
            break
    return r_t * np.exp(u)


class Grid:
    def __init__(self, rmin, rmax, Nmu, Nr, ghost=None, M=1.0, order=2,
                 rmap="log", r_transition=None, angular="fd", m=None,
                 spin=-2):
        """
        Parameters
        ----------
        rmin, rmax : physical radial extent (rmin < r_horizon for excision)
        Nmu        : number of interior angular cells
        Nr         : number of interior radial cells
        ghost      : ghost-cell width. Default (None) resolves to 2 for
                     order=2, 3 for order=4. order=4 requires ghost >= 3
                     (the centered 4th-order stencils reach +/-2, and the
                     4th-order Kreiss-Oliger 6th-difference operator reaches
                     +/-3).
        M          : mass parameter for the log map r = M * exp(x)
        order      : radial finite-difference order, 2 (default) or 4.
                     order=4 is additive/opt-in -- see grid.py module
                     docstring.
        rmap       : "log" (default) or "loguniform" (see module docstring)
        r_transition : radius r_t where "loguniform" turns from log to
                     uniform spacing; the far-zone cell is r_t * dx.
        angular    : "fd" (default) or "spectral" (see module docstring)
        m          : azimuthal mode number; required for angular="spectral"
                     (the nodes and basis depend on it)
        spin       : spin weight of the field (default -2)
        """
        if order not in (2, 4):
            raise ValueError(f"order must be 2 or 4, got {order!r}")
        if ghost is None:
            ghost = 2 if order == 2 else 3
        if order == 4 and ghost < 3:
            raise ValueError(
                f"order=4 requires ghost >= 3 (got ghost={ghost}): the "
                "centered 4th-order stencils reach +/-2 cells and the "
                "4th-order Kreiss-Oliger 6th-difference operator reaches "
                "+/-3 cells."
            )
        if rmap not in ("log", "loguniform"):
            raise ValueError(f"rmap must be 'log' or 'loguniform', got {rmap!r}")
        if rmap == "loguniform" and not (r_transition and r_transition > 0):
            raise ValueError("rmap='loguniform' needs r_transition > 0")
        if angular not in ("fd", "spectral"):
            raise ValueError(f"angular must be 'fd' or 'spectral', got {angular!r}")
        if angular == "spectral" and m is None:
            raise ValueError("angular='spectral' needs the azimuthal number m")
        self.rmap = rmap
        self.r_transition = r_transition if rmap == "loguniform" else None
        self.angular_mode = angular
        self.m = m
        self.spin = spin
        self.order = order
        self.ghost = ghost
        # Angular ghost width: same as radial for "fd", none for "spectral".
        self.ghost_mu = ghost if angular == "fd" else 0
        self.Nr = Nr
        self.Nmu = Nmu
        self.M = M
        self.rmin = rmin
        self.rmax = rmax

        # --- radial coordinate, uniform in x ---
        xmin = self.x_of_r(rmin)
        xmax = self.x_of_r(rmax)
        self.dx = (xmax - xmin) / Nr

        # x array including ghosts: Nr + 2*ghost cells
        g = ghost
        x_int = np.linspace(xmin + 0.5 * self.dx, xmax - 0.5 * self.dx, Nr)
        x_lo = x_int[0] - np.arange(g, 0, -1) * self.dx
        x_hi = x_int[-1] + np.arange(1, g + 1) * self.dx
        self._x = np.concatenate([x_lo, x_int, x_hi])

        self.r = self.r_of_x(self._x)     # shape (Nr + 2g,)
        if rmap == "log":
            self.drdx = self.r             # dr/dx = r for log map
            self.d2rdx2 = self.r           # d^2r/dx^2 = r for log map
        else:
            rt = self.r_transition
            self.drdx = self.r * rt / (self.r + rt)
            self.d2rdx2 = self.drdx * rt**2 / (self.r + rt)**2

        # Physical radial cell width at interior cells; the CFL time step
        # uses it: dr_local = drdx * dx.
        self.dr_cell = self.drdx[g : g + Nr] * self.dx   # shape (Nr,)

        # --- angular coordinate ---
        if angular == "fd":
            # staggered, uniform in mu
            self.dmu = 2.0 / Nmu
            mu_int = -1.0 + (np.arange(1, Nmu + 1) - 0.5) * self.dmu
            mu_lo = mu_int[0] - np.arange(g, 0, -1) * self.dmu
            mu_hi = mu_int[-1] + np.arange(1, g + 1) * self.dmu
            self._mu = np.concatenate([mu_lo, mu_int, mu_hi])
            # midpoint-rule weights for integrals over mu
            self.mu_weights = np.full(Nmu, self.dmu)
        else:
            self.dmu = None
            self._setup_spectral_mu()

        # 2D meshes (angular index along axis 0, radial along axis 1)
        self.MU, self.R = np.meshgrid(self._mu, self.r, indexing='ij')

        # Slice selecting interior (non-ghost) cells
        gm = self.ghost_mu
        self.interior = (slice(gm, gm + Nmu), slice(g, g + Nr))

    # ------------------------------------------------------------------
    # Coordinate maps
    # ------------------------------------------------------------------

    def x_of_r(self, r):
        """Computational coordinate x for physical radius r."""
        r = np.asarray(r, dtype=float)
        x = np.log(r / self.M)
        if self.rmap == "loguniform":
            x = x + r / self.r_transition
        return x

    def r_of_x(self, x):
        """Physical radius r for computational coordinate x."""
        if self.rmap == "log":
            return self.M * np.exp(x)
        return _r_of_x_loguniform(x, self.M, self.r_transition)

    @property
    def shape(self):
        return (self.Nmu + 2 * self.ghost_mu, self.Nr + 2 * self.ghost)

    @property
    def mu_interior(self):
        """Interior mu points, shape (Nmu,)."""
        return self._mu[self.ghost_mu:self.ghost_mu + self.Nmu]

    # ------------------------------------------------------------------
    # Spectral angular basis
    # ------------------------------------------------------------------

    def _setup_spectral_mu(self):
        """Gauss-Jacobi nodes and the orthonormal _sY_lm basis on them.

        Builds
          _mu         : nodes, ascending, shape (Nmu,)
          mu_weights  : w_k such that sum_k w_k f(mu_k) g(mu_k) equals
                        int_{-1}^{1} f g dmu exactly for f, g in the basis
          ell         : l of each basis function, shape (Nmu,)
          _Ybasis     : (Nmu, Nmu), column n = basis function n at the
                        nodes, normalized so 2 pi sum_k w_k Y_n Y_n' = delta
                        (the normalization of _sY_lm on the sphere)
          _to_modes   : (Nmu, Nmu) with c = _to_modes @ f
        """
        n_modes, m, spin = self.Nmu, self.m, self.spin
        alpha, beta = abs(m + spin), abs(m - spin)   # (1-mu)^alpha (1+mu)^beta
        mu_nodes, jacobi_weights = roots_jacobi(n_modes, alpha, beta)
        ascending = np.argsort(mu_nodes)
        mu_nodes, jacobi_weights = mu_nodes[ascending], jacobi_weights[ascending]
        weight_function = (1.0 - mu_nodes)**alpha * (1.0 + mu_nodes)**beta
        self._mu = mu_nodes
        self.mu_weights = jacobi_weights / weight_function
        self.ell = max(abs(m), abs(spin)) + np.arange(n_modes)
        basis_envelope = np.sqrt(weight_function)
        basis_values = np.empty((n_modes, n_modes))
        for degree in range(n_modes):
            basis_values[:, degree] = (basis_envelope
                                       * jacobi_polynomial(degree, alpha, beta, mu_nodes))
        # normalize with the quadrature, which is exact for these products
        norms = np.sqrt(2.0 * np.pi * np.sum(self.mu_weights[:, None] * basis_values**2,
                                             axis=0))
        basis_values /= norms[None, :]
        self._Ybasis = basis_values
        self._to_modes = 2.0 * np.pi * basis_values.T * self.mu_weights[None, :]

    def modal_operator(self, diag):
        """Matrix (Nmu, Nmu) acting on mu-columns that multiplies basis
        function n by diag[n] (spectral angular grid only)."""
        if self.angular_mode != "spectral":
            raise RuntimeError("modal_operator needs angular='spectral'")
        return self._Ybasis @ (np.asarray(diag)[:, None] * self._to_modes)

    def to_modes(self, field_values):
        """Basis coefficients of field_values along axis 0 (spectral grid only)."""
        return self._to_modes @ field_values

    def from_modes(self, mode_coefficients):
        """Field values at the nodes from basis coefficients."""
        return self._Ybasis @ mode_coefficients

    # ------------------------------------------------------------------
    # Finite-difference operators
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # order=4 one-sided (forward/backward) stencils in x -- private helpers
    # ------------------------------------------------------------------
    # Forward one-sided 1st/2nd derivative in x, reading i..i+4 / i..i+5.
    # "Backward" is the mirror image:
    # for the (odd) 1st derivative the coefficients are negated and the
    # read direction reversed; for the (even) 2nd derivative the
    # coefficients are unchanged, only the read direction reverses.

    def _dfdx_forward4(self, f, i):
        return (-25 * f[:, i] + 48 * f[:, i + 1] - 36 * f[:, i + 2]
                 + 16 * f[:, i + 3] - 3 * f[:, i + 4]) / (12.0 * self.dx)

    def _dfdx_backward4(self, f, i):
        return (25 * f[:, i] - 48 * f[:, i - 1] + 36 * f[:, i - 2]
                 - 16 * f[:, i - 3] + 3 * f[:, i - 4]) / (12.0 * self.dx)

    def _d2fdx2_forward4(self, f, i):
        return (45 * f[:, i] - 154 * f[:, i + 1] + 214 * f[:, i + 2]
                 - 156 * f[:, i + 3] + 61 * f[:, i + 4]
                 - 10 * f[:, i + 5]) / (12.0 * self.dx**2)

    def _d2fdx2_backward4(self, f, i):
        return (45 * f[:, i] - 154 * f[:, i - 1] + 214 * f[:, i - 2]
                 - 156 * f[:, i - 3] + 61 * f[:, i - 4]
                 - 10 * f[:, i - 5]) / (12.0 * self.dx**2)

    def dr(self, f):
        """First radial derivative d/dr f, using d/dr = (1/drdx) d/dx."""
        fx = np.empty_like(f)
        if self.order == 2:
            # Second-order centered difference in x for interior + 1 ghost band
            fx[:, 1:-1] = (f[:, 2:] - f[:, :-2]) / (2.0 * self.dx)
            # One-sided at boundaries (needed for outermost ghost only)
            fx[:, 0] = (-3 * f[:, 0] + 4 * f[:, 1] - f[:, 2]) / (2.0 * self.dx)
            fx[:, -1] = (3 * f[:, -1] - 4 * f[:, -2] + f[:, -3]) / (2.0 * self.dx)
        else:
            # Fourth-order centered difference, valid for columns with a
            # full +/-2 stencil in bounds; the outermost 2 columns on each
            # side (always ghost cells for ghost>=3) fall back to the
            # one-sided forward/backward stencils.
            n = f.shape[1]
            fx[:, 2:-2] = (-f[:, 4:] + 8 * f[:, 3:-1] - 8 * f[:, 1:-3]
                           + f[:, :-4]) / (12.0 * self.dx)
            fx[:, 0]  = self._dfdx_forward4(f, 0)
            fx[:, 1]  = self._dfdx_forward4(f, 1)
            fx[:, -1] = self._dfdx_backward4(f, n - 1)
            fx[:, -2] = self._dfdx_backward4(f, n - 2)
        return fx / self.drdx[np.newaxis, :]

    def drr(self, f):
        """Second radial derivative d^2/dr^2 f.

        d^2f/dr^2 = (f_xx - (d2rdx2/drdx) f_x) / drdx^2
        For the log map drdx = d2rdx2 = r, so (d2rdx2/drdx) = 1.
        """
        fxx = np.empty_like(f)
        if self.order == 2:
            fxx[:, 1:-1] = (f[:, 2:] - 2 * f[:, 1:-1] + f[:, :-2]) / self.dx**2
            fxx[:, 0] = (2 * f[:, 0] - 5 * f[:, 1] + 4 * f[:, 2] - f[:, 3]) / self.dx**2
            fxx[:, -1] = (2 * f[:, -1] - 5 * f[:, -2] + 4 * f[:, -3] - f[:, -4]) / self.dx**2
        else:
            n = f.shape[1]
            fxx[:, 2:-2] = (-f[:, 4:] + 16 * f[:, 3:-1] - 30 * f[:, 2:-2]
                            + 16 * f[:, 1:-3] - f[:, :-4]) / (12.0 * self.dx**2)
            fxx[:, 0]  = self._d2fdx2_forward4(f, 0)
            fxx[:, 1]  = self._d2fdx2_forward4(f, 1)
            fxx[:, -1] = self._d2fdx2_backward4(f, n - 1)
            fxx[:, -2] = self._d2fdx2_backward4(f, n - 2)
        fx = self.dr(f) * self.drdx[np.newaxis, :]   # recover f_x = drdx * f_r
        ratio = self.d2rdx2 / self.drdx               # = 1 for log map
        return (fxx - ratio[np.newaxis, :] * fx) / self.drdx[np.newaxis, :]**2

    def dr_onesided(self, f, i):
        """First radial derivative at column i, forward one-sided, reading
        only columns i..i+2 (order=2, 2nd order) or i..i+4 (order=4, 4th
        order) -- never i-1. Used for the near-horizon excision boundary
        (see TeukolskyRHS.one_sided_horizon)."""
        if self.order == 2:
            fx_i = (-3 * f[:, i] + 4 * f[:, i + 1] - f[:, i + 2]) / (2.0 * self.dx)
        else:
            fx_i = self._dfdx_forward4(f, i)
        return fx_i / self.drdx[i]

    def drr_onesided(self, f, i):
        """Second radial derivative at column i, forward one-sided, reading
        only columns i..i+3 (order=2, 2nd order) or i..i+5 (order=4, 4th
        order) -- never i-1."""
        if self.order == 2:
            fxx_i = (2 * f[:, i] - 5 * f[:, i + 1] + 4 * f[:, i + 2]
                     - f[:, i + 3]) / self.dx**2
        else:
            fxx_i = self._d2fdx2_forward4(f, i)
        fx_i = self.dr_onesided(f, i) * self.drdx[i]   # one-sided, not self.dr(f)
        ratio_i = self.d2rdx2[i] / self.drdx[i]          # = 1 for log map
        return (fxx_i - ratio_i * fx_i) / self.drdx[i]**2

    def angular(self, f):
        """Legendre operator d/dmu[(1-mu^2) d/dmu f], flux form.

        (1-mu^2) is evaluated at cell faces mu_{j+1/2} = mu_j + dmu/2.
        """
        mu = self._mu
        dmu = self.dmu
        # Face values of (1 - mu^2) between cells j and j+1
        mu_face = mu[:-1] + 0.5 * dmu          # shape (Nmu+2g-1,)
        w_face = 1.0 - mu_face**2

        # Flux at each face: F_{j+1/2} = (1-mu_{j+1/2}^2) * (f_{j+1} - f_j)/dmu
        F = w_face[:, np.newaxis] * (f[1:, :] - f[:-1, :]) / dmu

        # Divergence: (F_{j+1/2} - F_{j-1/2}) / dmu
        result = np.empty_like(f)
        result[1:-1, :] = (F[1:, :] - F[:-1, :]) / dmu
        # Boundary rows: one-sided (only needed inside ghost region, filled separately)
        result[0, :] = result[1, :]
        result[-1, :] = result[-2, :]
        return result

    # ------------------------------------------------------------------
    # Ghost-cell fills
    # ------------------------------------------------------------------

    def fill_ghosts_r(self, f, outer="sommerfeld", dt=None):
        """Fill radial ghost cells.

        Inner (excision): extrapolation from interior, exact for degree-2
          (order=2) or degree-4 (order=4) polynomials in x.
        Outer (Sommerfeld): d_t psi ~ -d_r psi - psi/r (approximate outgoing).
          When outer='extrapolate' or dt is None, uses the same-order
          extrapolation as the inner boundary.
        """
        g = self.ghost

        if self.order == 2:
            # Inner ghosts: extrapolate from interior
            # ghost at g-1: use interior[g], g+1, g+2
            f[:, g - 1] = 3 * f[:, g] - 3 * f[:, g + 1] + f[:, g + 2]
            if g >= 2:
                f[:, g - 2] = 3 * f[:, g - 1] - 3 * f[:, g] + f[:, g + 1]

            # Outer ghosts: extrapolate (Sommerfeld applied in RHS, not here)
            n = self.Nr + g   # index of last interior cell
            f[:, n] = 3 * f[:, n - 1] - 3 * f[:, n - 2] + f[:, n - 3]
            if g >= 2:
                f[:, n + 1] = 3 * f[:, n] - 3 * f[:, n - 1] + f[:, n - 2]
        else:
            # Degree-4 extrapolation (exact for quartic polynomials in x):
            #   f[j] = 5 f[j+1] - 10 f[j+2] + 10 f[j+3] - 5 f[j+4] + f[j+5]
            # Recurse outward one ghost column at a time (same structure as
            # the order=2 branch above, generalized to arbitrary ghost >= 3):
            # each new ghost column is filled using the g+1..g+5 (or the
            # already-filled ghost columns closer to the interior) nearest
            # values, exactly as fill_ghosts_r already does for order=2.
            for k in range(1, g + 1):
                j = g - k
                f[:, j] = (5 * f[:, j + 1] - 10 * f[:, j + 2]
                           + 10 * f[:, j + 3] - 5 * f[:, j + 4] + f[:, j + 5])

            n = self.Nr + g   # index of first outer ghost cell
            for k in range(1, g + 1):
                j = n + k - 1
                f[:, j] = (5 * f[:, j - 1] - 10 * f[:, j - 2]
                           + 10 * f[:, j - 3] - 5 * f[:, j - 4] + f[:, j - 5])

        return f

    def fill_ghosts_mu(self, f, parity):
        """Fill angular ghost cells by reflection across the poles.

        parity: sign factor for the reflected value (±1, typically (-1)**m).
        South pole (mu = -1): ghost cells at indices 0..g-1 mirror g..2g-1.
        North pole (mu = +1): ghost cells at n..n+g-1 mirror n-g..n-1.
        """
        g = self.ghost_mu
        if g == 0:
            return f
        n = self.Nmu + g   # first northern ghost index

        # South-pole ghosts: mu < -1
        for k in range(g):
            f[g - 1 - k, :] = parity * f[g + k, :]

        # North-pole ghosts: mu > +1
        for k in range(g):
            f[n + k, :] = parity * f[n - 1 - k, :]

        return f

    # ------------------------------------------------------------------
    # Kreiss-Oliger dissipation
    # ------------------------------------------------------------------

    def ko_dissipation_r(self, f, epsilon):
        """KO dissipation in radial direction.

        order=2: -eps/16 * fourth difference (unchanged).
        order=4: +eps/64 * sixth difference, stencil (1,-6,15,-20,15,-6,1).
          Note the SIGN FLIP relative to the 4th-difference case: for a
          Fourier mode, D4 -> +16 sin^4(kh/2) but D6 -> -64 sin^6(kh/2), so
          the 6th-difference term needs a '+' to remain dissipative (see
          test_ko_dissipation_r_order4_* below). Getting this wrong
          produces a slowly *growing* solution that is easy to mistake for
          a physical instability.
        """
        Q = np.zeros_like(f)
        if self.order == 2:
            Q[:, 2:-2] = -(epsilon / 16.0) * (
                f[:, :-4] - 4 * f[:, 1:-3] + 6 * f[:, 2:-2]
                - 4 * f[:, 3:-1] + f[:, 4:]
            ) / self.dx
        else:
            Q[:, 3:-3] = (epsilon / 64.0) * (
                f[:, :-6] - 6 * f[:, 1:-5] + 15 * f[:, 2:-4] - 20 * f[:, 3:-3]
                + 15 * f[:, 4:-2] - 6 * f[:, 5:-1] + f[:, 6:]
            ) / self.dx
        return Q

    def ko_dissipation_mu(self, f, epsilon):
        """KO dissipation in angular direction: -eps/16 * fourth difference."""
        Q = np.zeros_like(f)
        Q[2:-2, :] = -(epsilon / 16.0) * (
            f[:-4, :] - 4 * f[1:-3, :] + 6 * f[2:-2, :]
            - 4 * f[3:-1, :] + f[4:, :]
        ) / self.dmu
        return Q
