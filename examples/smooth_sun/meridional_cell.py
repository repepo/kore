#!/usr/bin/env python3
import os
import sys

import numpy as np
import scipy.fft
from scipy.integrate import quad

os.chdir(os.path.abspath(sys.argv[1]))
sys.path.insert(0, 'bin')
from parameters import par
import radial_profiles as rap

XT, DT = 0.86, 0.03
XR, DR = 0.765, 0.035
XS, DS = 0.72, 0.02
ro = par.r_out
rho = lambda r: rap.prf.density(np.atleast_1d(r), 0)
tau = lambda x: 0.5*(1 + np.tanh((x - XS)/DS))
top = lambda x: 0.5*(1 + np.tanh((x - XT)/DT))
ret = lambda x: np.exp(-((x - XR)/DR)**2)
rf = np.linspace(par.ricb, 1, 400001)
w = rho(rf)*rf*tau(rf*ro)
beta = np.trapezoid(w*top(rf*ro), rf)/np.trapezoid(w*ret(rf*ro), rf)
g = lambda r: (rho(r)[0]*r*(2/3)*tau(r*ro)*(top(r*ro) - beta*ret(r*ro)))
deg = max(par.N, 16) - 1
rl = 0.5*(par.ricb + 1) + 0.5*(1 - par.ricb)*np.cos(np.pi*np.arange(deg + 1)/deg)
rs = np.sort(rl)
psi = np.cumsum([quad(g, a, b, epsabs=0, epsrel=1e-13, limit=200)[0] for a, b in zip(np.r_[par.ricb, rs[:-1]], rs)])
psi -= psi[-1]*(rs - rs[0])/(rs[-1] - rs[0])
P = np.interp(rl, rs, psi)/(rho(rl)*rl)
c = scipy.fft.dct(P, type=1)/deg
c[0] /= 2
c[-1] /= 2
print('beta %.5f, Chebyshev tail |c_N|/max %.1e' % (beta, abs(c[-1])/abs(c).max()))
rr = np.linspace(max(par.ricb, 0.05), 1, 8)
np.savez('bgflow_mc_smooth.npz', nP=np.array([2, 4]), P=np.stack([c, -0.3*c]), nT=np.zeros(0, dtype=int),
         T=np.zeros((0, c.size)), ricb=par.ricb, rho_r=rr, rho=rho(rr))
