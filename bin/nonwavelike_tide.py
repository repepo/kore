'''
Forcing 16: the tide raised by a tidal potential in a body of any density profile, with or without a stable
stratification (thermal = 1). As in Ogilvie (2013, MNRAS 429, 613, section 4.4) the tide is split in two:
the equilibrium (non-wave-like) tide, computed here, and the wave-like tide, which kore solves for (the solution in
flow.npy). The whole tide is their sum. User guide: docs/tidal-forcing.md.

The potential is Psi = Psi0 r^2 Y_2^m e^{i(m phi + w t)}, w = forcing_frequency, in the Cowling approximation (the
tide does not change the body's own gravity g).

Equilibrium tide. The instantaneous hydrostatic response: the fluid follows the equipotentials, which the potential
moves radially by -zeta, zeta = Psi/g. Pressure and density change by p' = -rho0 Psi and rho' = rho0' zeta, a change
carried by the potential displacement
    xi_e = -grad(X Y_2^m),      div(rho0 grad(X Y)) = rho' Y,
that is, divided by rho0, with h1 = (ln rho0)',
    X'' + (2/r + h1) X' - 6 X/r^2 = h1 zeta,     X'(ricb) = 0,  X'(rcmb) = zeta(rcmb):
no radial motion at the inner wall, the equilibrium height at the outer one. solve_X finds X by Chebyshev
collocation. forcing_amplitude_cmb = a is that height (xi_r = -a Y_2^m at the outer wall), so that
zeta = a r^2 g(rcmb)/(rcmb^2 g(r)), lengths in units of the outer radius and g the structure's gravity profile.
With a uniform density X is the harmonic function of forcing 1.

Wave-like tide. The rest of the tide, an anelastic flow between walls at rest, driven by the Coriolis force on the
equilibrium flow u_e = lambda xi_e (lambda = i w),
    f = -2 Gaspard z x u_e.
The inertia of u_e is a gradient and drops out of the curls. Its viscous force is neglected (low Ekman number), as
in Ogilvie (2013).

Stable stratification (thermal = 1, N^2 = Beyonce g dS/dr). The hydrostatic response then also carries the
entropy of fluid displaced radially by -zeta, s_e = zeta dS/dr (Zahn's equilibrium tide). The potential flow
displaces the fluid by -X' instead, which equals -zeta only at the outer wall, so the entropy equation of the
wave-like tide gains the source
    Q = -lambda s_e - u_e,r dS/dr = lambda (dS/dr) (X' - zeta)
(entropy_source). Without Q the anelastic equations would miss the buoyancy forcing of the stable layer; with it, in
the quasi-static limit the whole tide is displaced by -zeta wherever N > 0. The thermal diffusion of s_e
(ThermaD > 0) is neglected, as the viscous force on u_e is.

nonwavelike_flow gives u_e, to add to the solution; spin_doctor.py writes the viscous dissipation of the wave-like,
equilibrium and whole tide to tide.dat (utils4pp.tide_dissipation).

Rows: the force is written in kore's components f = fq Y r + fs r grad Y + ft (r grad Y) x r (utils4pp.velocity,
coriolis) and turned into rows as reynolds_stress.Builder does (fP = fq, fB = fs, fC = -ft). The heat rows hold
r^h Q/L^3 (operators.entropy: h = 2 with thermal diffusion, 1 without), with the sign of their right-hand side
opposite to that of the momentum rows (B = +entropy there, -inertia in the momentum rows).
'''

import sys
import types
import numpy as np
import numpy.polynomial.chebyshev as npc
import scipy.fftpack as sft
import scipy.sparse as ss

from parameters import par
import utils as ut
import radial_profiles as rap


def _zeta(r, k=0):
    '''zeta = Psi/g and its derivative (k = 1), Psi = a r^2 g(rcmb)/rcmb^2'''
    a, ro = par.forcing_amplitude_cmb, ut.rcmb
    g0, g1 = rap.prf.gravity(r, 0), rap.graviX(r, 1)
    c = a*rap.prf.gravity(np.array([ro]), 0)[0]/ro**2
    if k == 0:
        return c*r**2/g0
    return c*(2*r/g0 - r**2*g1/g0**2)


def solve_X(nx=None):
    '''
    X of the equilibrium tide as a Chebyshev series on [ricb, rcmb] (numpy.polynomial.chebyshev coefficients in
    x = (2r - ricb - rcmb)/(rcmb - ricb)), by collocation at the Chebyshev-Lobatto points. Returns (coefficients,
    the relative size of the last 10% of them).
    '''
    ri, ro = par.ricb, ut.rcmb
    nx = int(nx or max(par.N, 64))
    x = np.cos(np.pi*np.arange(nx)/(nx - 1))
    r = ri + (ro - ri)*(x + 1)/2
    s = 2/(ro - ri)
    h1 = rap.logrhoX(r, 1)
    I = np.eye(nx)
    T0 = npc.chebvander(x, nx - 1)
    T1 = np.stack([npc.chebval(x, npc.chebder(I[k], 1)) for k in range(nx)], axis=1)*s
    T2 = np.stack([npc.chebval(x, npc.chebder(I[k], 2)) for k in range(nx)], axis=1)*s**2
    M = T2 + (2/r + h1)[:, None]*T1 - 6/r[:, None]**2*T0
    rhs = h1*_zeta(r)
    M[0], rhs[0] = T1[0], _zeta(np.array([ro]))[0]       # x = 1: the outer wall
    M[-1], rhs[-1] = T1[-1], 0.                           # x = -1: the inner wall
    c = np.linalg.solve(M, rhs)
    tail = np.abs(c[int(0.9*nx):]).max()/np.abs(c).max()
    return c, tail


_cache = {}


def X_profile(r):
    '''X and its first three derivatives at the radii r'''
    if 'c' not in _cache:
        _cache['c'], _cache['tail'] = solve_X()
    c = _cache['c']
    ri, ro = par.ricb, ut.rcmb
    s = 2/(ro - ri)
    x = (2*np.asarray(r, float) - ri - ro)/(ro - ri)
    return [npc.chebval(x, npc.chebder(c, k))*s**k if k else npc.chebval(x, c) for k in range(4)]


def nonwavelike_flow(r):
    '''q, q', q'' and s, s', s'' of the equilibrium flow u_e = -lambda grad(X Y) at degree 2 (kore's components),
    lambda = i w'''
    lam = 1j*par.forcing_frequency
    X0, X1, X2, X3 = X_profile(r)
    q = [-lam*X1, -lam*X2, -lam*X3]
    s = [-lam*X0/r, -lam*(X1/r - X0/r**2), -lam*(X2/r - 2*X1/r**2 + 2*X0/r**3)]
    return q, s


def force(r):
    '''
    The force f = -2 Gaspard z x u_e at the radii r: {l: [[fq, fq'], [fs, fs'], [ft, ft']]} for the degrees of the
    run (utils4pp.coriolis with the flow at degree 2 only: l = 2 itself, l = 1 and 3 through the toroidal part)
    '''
    m, G = par.m, par.Gaspard
    lp, lt, ll = ut.ell(m, par.lmax, par.symm)
    q, s = nonwavelike_flow(r)
    z = np.zeros(np.size(r), dtype=complex)
    F = {l: [[z, z], [z, z], [z, z]] for l in ll}
    if 2 in lp:   # rad = -i m s, con = -i m (q + s)/6 of the Coriolis force (times 2 Gaspard), f = -that
        F[2] = [[2*G*1j*m*s[d] for d in (0, 1)], [2*G*1j*m*(q[d] + s[d])/6 for d in (0, 1)], [z, z]]
    if 3 in lt:   # l = 3, l - 1 = 2: tor = sqrt(9 - m^2)(q + s - 3 s)/15
        F[3] = [[z, z], [z, z], [-2*G*np.sqrt(9 - m**2)*(q[d] - 2*s[d])/15 for d in (0, 1)]]
    if 1 in lt:   # l = 1, l + 1 = 2: tor = -sqrt((2 - m)(2 + m))(q + 3 s)/10
        F[1] = [[z, z], [z, z], [2*G*np.sqrt((2 - m)*(2 + m))*(q[d] + 3*s[d])/10 for d in (0, 1)]]
    return F, q, s


def entropy_source(r):
    '''the source Q = lambda (dS/dr) (X' - zeta) of the wave-like tide's entropy equation (thermal = 1)'''
    r = np.asarray(r, float)
    lam = 1j*par.forcing_frequency
    return lam*rap.prf.gradS(r)*(X_profile(r)[1] - _zeta(r))


def force_components(radii):
    '''the force at the radii, for spin_doctor's energy budget (utils4pp.body_force_terms)'''
    return force(np.asarray(radii, float))[0]


def rhs(verbose=True):
    '''the right-hand side (length ut.sizmat) of forcing 16: the rows of P_2 and of T_1, T_3 (and of s_2 with thermal = 1)'''
    import reynolds_stress as rs
    if par.ricb <= 0:
        sys.exit('forcing 16 needs an inner core (ricb > 0)')
    N = par.N
    x = np.cos(np.pi*(np.arange(N) + 0.5)/N)   # the nodes of utils.chebco_f
    r = par.ricb + (ut.rcmb - par.ricb)*(x + 1)/2
    S0, S1, S2, S3 = [ut.Slam(k, N) for k in range(4)]
    bd = types.SimpleNamespace(N=N, S={'u': S3*S2*S1*S0, 'v': S1*S0}, gbx={'u': 4, 'v': 2},
                               rowpar={'u': 1, 'v': 1}, tail=0.)
    if par.thermal:   # the heat rows, C^(2) with diffusion (2 bc rows), C^(0) without
        bd.S['h'], bd.gbx['h'], bd.rowpar['h'] = (S1*S0, 2, 1) if par.ThermaD > 0 else (ss.identity(N, format='csr'), 0, 1)
    rho0 = rap.prf.density(r, 0)
    F, q, s = force(r)
    lp, lt, _ = ut.ell(par.m, par.lmax, par.symm)
    out = np.zeros(ut.sizmat, dtype=complex)
    allvals = []   # the rows' values, for one Chebyshev tail over all of them (a block can be ~0: l = 2 at uniform density)
    for i, l in enumerate(lp):
        if l != 2:
            continue
        L = 6.
        fP = F[2][0][0]
        fB, dfB = F[2][1]
        vals = r**(par.rpower_u - 2)*rho0**par.rhopower_u*(fP - fB - r*dfB)/L**2
        out[i*ut.N1:(i + 1)*ut.N1] = rs.Builder.to_section(bd, vals, 'u')[:, 0]
        allvals.append(vals)
    for i, l in enumerate(lt):
        if l not in (1, 3):
            continue
        L = l*(l + 1.)
        fC = -F[l][2][0]
        vals = -r**(par.rpower_v - 1)*rho0**par.rhopower_v*fC/L**2
        out[ut.n + i*ut.N1:ut.n + (i + 1)*ut.N1] = rs.Builder.to_section(bd, vals, 'v')[:, 0]
        allvals.append(vals)
    if par.thermal and 2 in lp:   # the entropy source of the stable layer, in the l = 2 heat rows
        i = list(lp).index(2)
        hpow = ut.decode_label('h0_D0')[1]   # r^hpow: 2 with thermal diffusion, 1 without (submatrices, operators.entropy)
        vals = -r**hpow*entropy_source(r)/6.**3
        out[ut.offset['h'] + i*ut.N1:ut.offset['h'] + (i + 1)*ut.N1] = rs.Builder.to_section(bd, vals, 'h')[:, 0]
        allvals.append(vals)
    cs = [np.abs(sft.dct(v)/N) for v in allvals]
    cmax = max(c.max() for c in cs)
    tail = max(c[int(0.9*N):].max() for c in cs)/cmax if cmax > 0 else 0.
    if verbose:
        X0, X1 = X_profile(np.array([par.ricb, ut.rcmb]))[:2]
        print('--------------------------------------------')
        print(' Tide of a tidal potential, wave-like part (forcing 16, Ogilvie 2013), (l, m) = (2, %d)' % par.m)
        print(" equilibrium tide X: X'(ricb) = %.2e, X'(rcmb) = %.6e (a = %g), Chebyshev tail %.1e"
              % (abs(X1[0]), X1[1].real, par.forcing_amplitude_cmb, _cache['tail']))
        if par.thermal:
            print(' stable stratification: entropy source lambda (dS/dr)(X\' - zeta) in the l = 2 heat rows')
        print(' Chebyshev tail of the rows %.1e%s' % (tail, '  WARNING: raise N' if tail > 1e-6 else ''))
        print('--------------------------------------------')
    return out
