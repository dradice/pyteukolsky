"""
Verify the mode equation ('MODE') the code evolves, following Campanelli et al.
(2001), gr-qc/0010034.

Two checks:
  CHECK 1 (the direct question):
    The mode equation must be the angular reduction psi = psi_m * exp(i m phi)
    of the 3D 'PTC' equation that the code evolves.

  CHECK 2 (sanity of the parent):
    The PTC equation should follow from the 'big psi_4' Teukolsky equation
    via psi = (r - i a cos theta)^4 psi_4, up to an overall
    nonzero factor (which the second-derivative coefficients fix to 2*Sigma*zeta^4).

  CHECK 3 (numerics: angular variable mu = cos theta):
    Confirms the substitution used by the solver. The angular sector of the
    mode equation, written with mu = cos theta, becomes the Legendre-type
    operator  -d/dmu[(1-mu^2) d/dmu]  with potential  (2 mu - m)^2/(1-mu^2) - 2.

  CHECK 4 (waveform extraction: psi_4 from psi_m, and the tetrad rescaling):
    The evolved field is psi = zeta^4 psi_4 with zeta = r - i a cos theta, so
    the horizon-penetrating (Kerr-Schild) Weyl scalar is
        psi_4^KS  = psi_m e^{i m phi} / zeta^4.
    Its outgoing radial solution falls as 1/r (verified here by the large-r
    indicial exponent of the mode radial operator), so psi_4^KS ~ 1/r^5 and does
    NOT peel. The Kinnersley / radiation-frame scalar is recovered by undoing the
    l -> Delta l horizon-regularising boost (psi_4 ~ n^2, n -> n/Delta):
        psi_4^Kin = Delta^2 psi_4^KS,
    whose radial part zeta^4 psi_4^Kin = Delta^2 psi_m ~ r^3, matching the
    standard s=-2 outgoing Teukolsky peeling r^{-1-2s_spin} = r^3.
    (Implemented as pyteukolsky.diagnostics.psi4_kinnersley.)

  CHECK 5 (spectral angular grid: eigenvalues of the angular operator):
    pyteukolsky.equation.TeukolskyRHS sets, on the spectral grid,
        d/dmu[(1-mu^2) d/dmu] - V   acting on _{-2}Y_lm  =  -(l-2)(l+3) _{-2}Y_lm,
    with V = (2 mu - m)^2/(1-mu^2) - 2. Checked exactly for l = 2..8 and every
    m, with _{-2}Y_lm written as in pyteukolsky.initialdata.swsh (Wigner d through
    a Jacobi polynomial; the normalisation does not enter).

  CHECK 6 (log-uniform radial map):
    pyteukolsky.grid with rmap="loguniform" uses x = ln(r/M) + r/r_t and
        drdx = r r_t/(r + r_t),   d2rdx2 = drdx r_t^2/(r + r_t)^2,
    and Grid.drr computes d^2f/dr^2 = (f_xx - (d2rdx2/drdx) f_x)/drdx^2.
    Both are checked against the chain rule.

  CHECK 7 (QNM excitation, pyteukolsky.excitation):
    (a) the Laplace transform psi_hat = int_0^inf exp(i w t) psi dt of the a = 0
        single-l equation is
          Delta psi_hat'' + (C_r - i w B) psi_hat' + (A w^2 - i w C_v - lam) psi_hat
              = -(A v0 - i w A psi0 - B psi0' - C_v psi0);
    (b) with weight = Delta^2 (r-2)^(-4 i w) and p = weight Delta, the operator
        times weight is (p psi')' + weight (A w^2 - i w C_v - lam) psi;
    (c) the coefficients of the recurrence for the series about r = 2
        (excitation.horizon_series) follow from the equation in x = r - 2;
    (d) p (R1 R2' - R1' R2) is independent of r for two solutions.
"""
import sympy as sp

t, r, th, ph = sp.symbols('t r theta varphi', real=True)
M, a, m = sp.symbols('M a m', real=True)
I = sp.I
c, s = sp.cos(th), sp.sin(th)

Sigma = r**2 + a**2*c**2
Delta = r**2 - 2*M*r + a**2
zeta  = r - I*a*c          # psi = zeta^4 * psi_4

# ----------------------------------------------------------------------
# helper: extract the coefficient of every derivative of a function f
# ----------------------------------------------------------------------
def op_coeffs(expr, f, varlist):
    """Return dict {derivative_descriptor : coefficient} for a linear
    differential operator 'expr' acting on Function f(*varlist)."""
    expr = sp.expand(expr)
    derivs = expr.atoms(sp.Derivative) | {f}
    out = {}
    for d in derivs:
        co = expr.coeff(d)
        if co != 0:
            out[d] = sp.simplify(co)
    return out

def compare(opA, opB, f, name):
    diff = sp.expand(opA - opB)
    diff = sp.simplify(diff)
    print(f"\n=== {name} ===")
    if diff == 0:
        print("  IDENTICAL  ->  difference simplifies to 0")
        return
    # not zero: report residual term by term
    print("  NOT identical. Residual collected by derivative:")
    da = op_coeffs(diff, f, [t, r, th, ph])
    for d, co in da.items():
        cco = sp.simplify(co)
        if cco != 0:
            print(f"    coeff of {d}:  {cco}")

# ======================================================================
# CHECK 1 : mode eq  vs  angular reduction of the PTC eq
# ======================================================================
print("#"*70)
print("CHECK 1 : mode equation  vs  reduction of the 3D PTC equation")
print("#"*70)

psi   = sp.Function('psi')(t, r, th, ph)
psi_m = sp.Function('psi_m')(t, r, th)

def PTC(P):
    # 3D equation for psi = zeta^4 psi_4 that the code evolves
    return ( (Sigma + 2*M*r)*sp.diff(P, t, 2)
             - Delta*sp.diff(P, r, 2)
             - 6*(r - M)*sp.diff(P, r)
             - (1/s)*sp.diff(s*sp.diff(P, th), th)
             - (1/s**2)*sp.diff(P, ph, 2)
             - 4*M*r*sp.diff(P, t, r)
             - 2*a*sp.diff(P, r, ph)
             + (4*I*c/s**2)*sp.diff(P, ph)          # 4 i cot/ sin = 4 i cos / sin^2
             - (4*r + 4*I*a*c + 6*M)*sp.diff(P, t)
             + 2*(3*sp.cot(th)**2 - 1/s**2)*P )

def MODE(F):
    # per-m angular reduction (the paper's claimed result)
    return ( (Sigma + 2*M*r)*sp.diff(F, t, 2)
             - Delta*sp.diff(F, r, 2)
             - (2*a*I*m + 6*r - 6*M)*sp.diff(F, r)
             - (1/s)*sp.diff(s*sp.diff(F, th), th)
             - 4*M*r*sp.diff(F, t, r)
             - (4*r + 4*I*a*c + 6*M)*sp.diff(F, t)
             + (4*sp.cot(th)**2 - 2 + m**2/s**2 - 4*m*sp.cot(th)/s)*F )

# substitute the single mode psi = psi_m * exp(i m phi) into PTC and divide it out
reduced = sp.expand( PTC(psi_m*sp.exp(I*m*ph)) / sp.exp(I*m*ph) )
claimed = MODE(psi_m)
compare(reduced, claimed, psi_m, "PTC reduced to mode m   vs   paper's mode equation")

# ======================================================================
# CHECK 2 : PTC eq  vs  (big psi_4 eq) under psi = zeta^4 psi_4
# ======================================================================
print()
print("#"*70)
print("CHECK 2 : PTC equation  vs  big psi_4 equation  (psi = zeta^4 psi_4)")
print("#"*70)

def BIG(P4):
    # full psi_4 Teukolsky equation, acting on psi_4
    secn = ( sp.Rational(1,2)*(Sigma + 2*M*r)/Sigma*sp.diff(P4, t, 2)
             - sp.Rational(1,2)*Delta/Sigma*sp.diff(P4, r, 2)
             - 2*M*r/Sigma*sp.diff(P4, r, t)
             - a/Sigma*sp.diff(P4, r, ph)
             - sp.Rational(1,2)*(1/Sigma)*sp.diff(P4, th, 2)
             - sp.Rational(1,2)*(1/(s**2*Sigma))*sp.diff(P4, ph, 2) )
    Cr = -( 3*a**2*(r-M)*c**2 + r*(7*r**2 + 4*a**2 - 11*M*r) + 4*I*a*c*Delta )/Sigma**2
    Ct = -( r**2*(2*r+11*M) + a**2*(2*r-3*M)*c**2
            - 2*I*a*(r**2 + 7*M*r + a**2*c**2)*c )/(Sigma*(r - I*a*c)**2)
    Cth= -( (r**2 + 8*a**2 - 9*a**2*c**2)*c + 2*I*a*r*(4 - 5*c**2) )/(2*Sigma*(r - I*a*c)**2*s)
    Cph= -( 4*a*r*(s**2 - c**2) - 2*I*(r**2 + 2*a**2 - 3*a**2*c**2)*c )/(Sigma*(r - I*a*c)**2*s**2)
    C0 = ( 24*M*r*s**2 - 19*r**2 + (21*r**2 - 9*a**2 + 7*a**2*c**2)*c**2
           - 2*I*a*((7*r - 6*M)*c**2 - (5*r - 6*M))*c )/(Sigma*(r - I*a*c)**2*s**2)
    return ( secn + Cr*sp.diff(P4, r) + Ct*sp.diff(P4, t)
             + Cth*sp.diff(P4, th) + Cph*sp.diff(P4, ph) + C0*P4 )

# big eq written for psi_4 = zeta^-4 psi, multiplied by 2*Sigma*zeta^4
big_in_psi = sp.expand( BIG(zeta**(-4)*psi) * (2*Sigma*zeta**4) )
ptc        = PTC(psi)
compare(big_in_psi, ptc, psi, "2*Sigma*zeta^4 * BIG[zeta^-4 psi]   vs   PTC[psi]")

# ======================================================================
# CHECK 3 : angular sector under the substitution mu = cos(theta)
# ======================================================================
print()
print("#"*70)
print("CHECK 3 : angular sector rewritten with mu = cos(theta)")
print("#"*70)

mu = sp.Symbol('mu', real=True)

def to_mu(expr):
    """Replace cos(theta) -> mu and sin(theta) -> sqrt(1-mu^2)."""
    return expr.subs({c: mu, s: sp.sqrt(1 - mu**2)})

# --- 3a: the potential V collapses to (2 mu - m)^2/(1-mu^2) - 2 ---
# V written purely with c = cos(theta), s = sin(theta) (cot = c/s).
V_theta = 4*(c/s)**2 - 2 + m**2/s**2 - 4*m*(c/s)/s
V_mu    = (2*mu - m)**2/(1 - mu**2) - 2
res_V   = sp.simplify(to_mu(V_theta) - V_mu)
print("\n--- 3a: potential V(theta) -> (2 mu - m)^2/(1-mu^2) - 2 ---")
print("  residual =", res_V, " ->", "OK" if res_V == 0 else "MISMATCH")

# --- 3b: full angular contribution to the mode equation ---
# angular part of MODE acting on F:        -(1/s) d/dth( s dF/dth ) + V F
# claim (with F = g(mu), mu = cos theta):  -d/dmu[(1-mu^2) dF/dmu] + V_mu F
a_   = sp.symbols('a0:6')                      # generic quintic test function
g_mu = sum(a_[k]*mu**k for k in range(6))
g_th = g_mu.subs(mu, c)                        # the same F as a function of theta

ang_theta = -(1/s)*sp.diff(s*sp.diff(g_th, th), th) + V_theta*g_th
ang_mu    = -sp.diff((1 - mu**2)*sp.diff(g_mu, mu), mu) + V_mu*g_mu

res_ang = sp.simplify(ang_theta - ang_mu.subs(mu, c))
print("\n--- 3b: full angular operator (generic quintic test function) ---")
print("  [theta-form] - [mu-form] =", res_ang,
      " ->", "OK" if res_ang == 0 else "MISMATCH")

# ======================================================================
# CHECK 4 : psi_4 extraction and the Kerr-Schild -> Kinnersley rescaling
# ======================================================================
print()
print("#"*70)
print("CHECK 4 : psi_4 = psi_m e^{i m phi}/zeta^4  and  psi_4^Kin = Delta^2 psi_4^KS")
print("#"*70)

# Large-r indicial exponent of the mode RADIAL operator (Schwarzschild, a=0):
# with psi_m = e^{-i omega t} R(r), the radial ODE is
#     Delta R'' + (Cr - i omega B) R' + (A omega^2 - i omega Cv + lam) R = 0,
# and the OUTGOING solution behaves as R ~ e^{i omega r} r^s at large r.
Mr, wr = sp.symbols('M omega', real=True, positive=True)
rr, ss, lam = sp.symbols('r s lambda')
Delta0 = rr**2 - 2*Mr*rr        # a = 0
A0     = rr**2 + 2*Mr*rr
Cr0    = 6*rr - 6*Mr
B0     = 4*Mr*rr
Cv0    = 4*rr + 6*Mr

def outgoing_exponent(Delta, A, Cr, B, Cv):
    """Solve the leading large-r balance for s in R = e^{i omega r} r^s."""
    P = Cr - sp.I*wr*B
    Q = A*wr**2 - sp.I*wr*Cv + lam
    # For R = e^{i w r} r^s:  R'/R = i w + s/r,  R''/R = (i w + s/r)^2 - s/r^2
    L_over_R = sp.expand(Delta*((sp.I*wr + ss/rr)**2 - ss/rr**2)
                         + P*(sp.I*wr + ss/rr) + Q)
    pmax = max(int(t.as_independent(rr)[1].as_base_exp()[1]) if t.has(rr) else 0
               for t in L_over_R.as_ordered_terms())
    lead = sp.simplify(L_over_R.coeff(rr, pmax))
    return sp.simplify(sp.solve(sp.Eq(lead, 0), ss)[0])

s_ks = outgoing_exponent(Delta0, A0, Cr0, B0, Cv0)
re_ks = sp.re(s_ks)
print("\n--- 4a: outgoing radial exponent of psi_m = zeta^4 psi_4^KS ---")
print(f"  s = {s_ks}   ->   |psi_m| ~ r^(Re s) = r^{re_ks}")
print("  ->", "OK (falls as 1/r; hence psi_4^KS = psi_m/zeta^4 ~ 1/r^5)"
      if re_ks == -1 else "UNEXPECTED")

# Kinnersley radial part is Delta^2 * (zeta^4 psi_4^KS) = Delta^2 * R.
# Delta^2 ~ r^4 at large r, so the magnitude exponent shifts by +4.
re_kin      = re_ks + 4
s_spin      = -2
peel_expect = -1 - 2*s_spin       # standard s=-2 outgoing Teukolsky: r^{-1-2s}
print("\n--- 4b: Kinnersley psi_4^Kin = Delta^2 psi_4^KS restores peeling ---")
print(f"  zeta^4 psi_4^Kin = Delta^2 psi_m ~ r^{re_kin}   "
      f"(standard s=-2 outgoing r^{{-1-2s}} = r^{peel_expect})")
print("  ->", "OK -> psi_4^Kin ~ 1/r (peels)" if re_kin == peel_expect
      else "MISMATCH")


# ======================================================================
# CHECK 5 : spectral angular grid, eigenvalues of d/dmu[(1-mu^2) d/dmu] - V
# ======================================================================
print()
print("#"*70)
print("CHECK 5 : d/dmu[(1-mu^2) d/dmu] - V on _{-2}Y_lm gives -(l-2)(l+3) _{-2}Y_lm")
print("#"*70)


def swsh_profile(ell, m_int, spin=-2):
    """_{spin}Y_lm(mu) up to normalisation, as in initialdata.swsh."""
    m_prime = -spin
    k = min(ell + m_int, ell - m_int, ell + m_prime, ell - m_prime)
    alpha = abs(m_int - m_prime)
    beta = 2*ell - 2*k - alpha
    half_sin = sp.sqrt((1 - mu)/2)
    half_cos = sp.sqrt((1 + mu)/2)
    return half_sin**alpha * half_cos**beta * sp.jacobi(k, alpha, beta, mu)


eigen_failures = []
for ell in range(2, 9):
    for m_int in range(-ell, ell + 1):
        Y = swsh_profile(ell, m_int)
        V_m = V_mu.subs(m, m_int)
        lhs = sp.diff((1 - mu**2)*sp.diff(Y, mu), mu) - V_m*Y
        residual = sp.simplify(sp.expand(lhs + (ell - 2)*(ell + 3)*Y) / Y)
        if residual != 0:
            eigen_failures.append((ell, m_int, residual))
print("\n--- 5a: l = 2..8, every m ---")
print("  ->", "OK" if not eigen_failures else f"MISMATCH {eigen_failures}")

# ======================================================================
# CHECK 6 : log-uniform radial map
# ======================================================================
print()
print("#"*70)
print("CHECK 6 : rmap='loguniform', x = ln(r/M) + r/r_t")
print("#"*70)

r_map, M_map, r_t = sp.symbols('r M r_t', positive=True)
x_of_r = sp.log(r_map/M_map) + r_map/r_t
drdx_chain = 1/sp.diff(x_of_r, r_map)                  # dr/dx = 1/(dx/dr)
d2rdx2_chain = sp.diff(drdx_chain, r_map)*drdx_chain    # d/dx = drdx d/dr
drdx_code = r_map*r_t/(r_map + r_t)
d2rdx2_code = drdx_code*r_t**2/(r_map + r_t)**2
res_drdx = sp.simplify(drdx_chain - drdx_code)
res_d2rdx2 = sp.simplify(d2rdx2_chain - d2rdx2_code)
print("\n--- 6a: drdx = r r_t/(r + r_t) ---")
print("  residual =", res_drdx, " ->", "OK" if res_drdx == 0 else "MISMATCH")
print("\n--- 6b: d2rdx2 = drdx r_t^2/(r + r_t)^2 ---")
print("  residual =", res_d2rdx2, " ->", "OK" if res_d2rdx2 == 0 else "MISMATCH")

# Grid.drr: f(r(x)); f_x = drdx f_r and f_xx = d2rdx2 f_r + drdx^2 f_rr, so
# f_rr = (f_xx - (d2rdx2/drdx) f_x)/drdx^2.
x_sym = sp.Symbol('x')
r_of_x = sp.Function('r_of_x')(x_sym)
f = sp.Function('f')
f_x = sp.diff(f(r_of_x), x_sym)
f_xx = sp.diff(f(r_of_x), x_sym, 2)
drdx_x = sp.diff(r_of_x, x_sym)
d2rdx2_x = sp.diff(r_of_x, x_sym, 2)
f_rr_code = (f_xx - (d2rdx2_x/drdx_x)*f_x)/drdx_x**2
f_rr_true = sp.Subs(sp.diff(f(r_map), r_map, 2), r_map, r_of_x).doit()
res_drr = sp.simplify(f_rr_code - f_rr_true)
print("\n--- 6c: Grid.drr, f_rr = (f_xx - (d2rdx2/drdx) f_x)/drdx^2 ---")
print("  residual =", res_drr, " ->", "OK" if res_drr == 0 else "MISMATCH")


# ======================================================================
# CHECK 7 : QNM excitation (pyteukolsky.excitation), a = 0, M = 1
# ======================================================================
print()
print("#"*70)
print("CHECK 7 : Laplace transform, Sturm-Liouville form and horizon series")
print("#"*70)

rx, w, tt = sp.symbols('r omega t')
ell_s = sp.Symbol('l')
lam_s = (ell_s - 2)*(ell_s + 3)

# The coefficients are taken from MODE (the equation the solver evolves) at
# a = 0, M = 1, so this check fails if the solver's equation changes:
#     A f_tt - B f_tr - C_v f_t - Delta f_rr - C_r f_r + (angular part) = 0.
# By CHECK 3 and 5 the angular part of MODE acting on _{-2}Y_lm gives
# lam = (l-2)(l+3) times it.
field = sp.Function('f')(t, r, th)
mode_a0 = sp.expand(MODE(field).subs({a: 0, M: 1}))
of = lambda *variables: sp.simplify(mode_a0.coeff(sp.diff(field, *variables))).subs(r, rx)
A_s, B_s, Cv_s = of((t, 2)), -of(t, r), -of(t)
D_s, Cr_s = -of((r, 2)), -of(r)
radial_part = (A_s.subs(rx, r)*sp.diff(field, t, 2) - B_s.subs(rx, r)*sp.diff(field, t, r)
               - Cv_s.subs(rx, r)*sp.diff(field, t) - D_s.subs(rx, r)*sp.diff(field, r, 2)
               - Cr_s.subs(rx, r)*sp.diff(field, r))
angular_part = sp.expand(mode_a0 - radial_part)
# what is left may contain neither t- or r-derivatives nor r itself
angular_only = not any(d.has(t) or d.has(r) for derivative in angular_part.atoms(sp.Derivative)
                       for d in derivative.variables) and not angular_part.subs(field, sp.Function('g')(th)).doit().has(r)
written = [rx**2 + 2*rx, 4*rx, 4*rx + 6, rx**2 - 2*rx, 6*rx - 6]     # as in excitation.py
res_0 = [sp.simplify(derived - typed) for derived, typed in zip([A_s, B_s, Cv_s, D_s, Cr_s], written)]
print("\n--- 7-0: A, B, C_v, Delta, C_r of excitation.py are those of MODE at a = 0, M = 1 ---")
print("  residuals =", res_0, "; rest of MODE is purely angular:", angular_only,
      " ->", "OK" if all(x == 0 for x in res_0) and angular_only else "MISMATCH")

# (a) d_t -> -i w after integrating by parts from t = 0:
#     L[d_t psi] = -psi0 - i w psi_hat,  L[d_tt psi] = -v0 + i w psi0 - w^2 psi_hat.
P_hat = sp.Function('P')(rx)
p0, v0f = sp.Function('psi0')(rx), sp.Function('v0')(rx)
transform_t = -p0 - sp.I*w*P_hat
transform_tt = -v0f + sp.I*w*p0 - w**2*P_hat
transform_tr = sp.diff(transform_t, rx)
pde = (A_s*transform_tt - B_s*transform_tr - Cv_s*transform_t
       - D_s*sp.diff(P_hat, rx, 2) - Cr_s*sp.diff(P_hat, rx) + lam_s*P_hat)
claimed = -(D_s*sp.diff(P_hat, rx, 2) + (Cr_s - sp.I*w*B_s)*sp.diff(P_hat, rx)
            + (A_s*w**2 - sp.I*w*Cv_s - lam_s)*P_hat) \
          - (A_s*v0f - sp.I*w*A_s*p0 - B_s*sp.diff(p0, rx) - Cv_s*p0)
res_a = sp.simplify(sp.expand(pde - claimed))
print("\n--- 7a: Laplace-transformed equation and source ---")
print("  residual =", res_a, " ->", "OK" if res_a == 0 else "MISMATCH")

# (b) Sturm-Liouville form: (p f')' = weight (Delta f'' + (C_r - i w B) f')
weight_s = D_s**2*sp.exp(-4*sp.I*w*sp.log(rx - 2))
p_s = weight_s*D_s
fx = sp.Function('f')(rx)
res_b = sp.simplify(sp.diff(p_s*sp.diff(fx, rx), rx)
                    - weight_s*(D_s*sp.diff(fx, rx, 2) + (Cr_s - sp.I*w*B_s)*sp.diff(fx, rx)))
print("\n--- 7b: (p f')' = weight [Delta f'' + (C_r - i w B) f'] ---")
print("  residual =", res_b, " ->", "OK" if res_b == 0 else "MISMATCH")

# (c) horizon series: with x = r - 2 the equation is
#     (2x + x^2) f'' + (P0 + P1 x) f' + (Q0 + Q1 x + Q2 x^2) f = 0
xs = sp.Symbol('x')
first_x = sp.expand((Cr_s - sp.I*w*B_s).subs(rx, xs + 2))
zeroth_x = sp.expand((A_s*w**2 - sp.I*w*Cv_s - lam_s).subs(rx, xs + 2))
P0, P1 = 6 - 8*sp.I*w, 6 - 4*sp.I*w
Q0, Q1, Q2 = 8*w**2 - 14*sp.I*w - lam_s, 6*w**2 - 4*sp.I*w, w**2
res_c = [sp.simplify(first_x - (P0 + P1*xs)),
         sp.simplify(zeroth_x - (Q0 + Q1*xs + Q2*xs**2)),
         sp.simplify(sp.expand(D_s.subs(rx, xs + 2)) - (2*xs + xs**2))]
print("\n--- 7c: coefficients of the horizon-series recurrence ---")
print("  residuals =", res_c, " ->", "OK" if all(r == 0 for r in res_c) else "MISMATCH")

# (d) d/dr [p (R1 R2' - R1' R2)] = 0 when R1, R2 solve the homogeneous equation
R1, R2 = sp.Function('R1')(rx), sp.Function('R2')(rx)
second_of = lambda R: -((Cr_s - sp.I*w*B_s)*sp.diff(R, rx)
                        + (A_s*w**2 - sp.I*w*Cv_s - lam_s)*R)/D_s
wronskian = p_s*(R1*sp.diff(R2, rx) - sp.diff(R1, rx)*R2)
dW = sp.diff(wronskian, rx).subs({sp.diff(R1, rx, 2): second_of(R1), sp.diff(R2, rx, 2): second_of(R2)})
res_d = sp.simplify(dW)
print("\n--- 7d: p W independent of r ---")
print("  residual =", res_d, " ->", "OK" if res_d == 0 else "MISMATCH")
