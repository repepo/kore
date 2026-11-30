#!/usr/bin/env python3
'''
kore solver script. Writes solutions to disk.

To use, optionally export extra runtime solver options:
> export opts='...'

and then execute:
> mpiexec -n ncpus ./bin/solve.py $opts

Solver options are taken from par.petsc_opts (see params_default.py); options given on the
command line take precedence.

You can use the spin_doctor.py script after the solutions are written to disk.
'''

from timeit import default_timer as timer
t_start = timer()  # wall clock from here, before scipy/petsc/utils are imported
import sys
import slepc4py
slepc4py.init(sys.argv)
from petsc4py import PETSc
from slepc4py import SLEPc
import scipy.io as sio
import scipy.sparse as ss
import numpy as np

from parameters import par
import utils as ut



def load_rhs(fname):
    '''
    This rank's rows of the right-hand sides in fname (B_forced.npz, one per column), as a dense array, and their
    number: memory-mapped like A, so that a large rsf_nsamp is not read in full by every rank.
    '''
    ncol = int(ut.load_npz_mmap(fname)['shape'][1])
    n, Istart, Iend, indptr, indices, data = load_rows(fname)
    return ss.csr_matrix((data, indices, indptr), shape=(Iend-Istart, ncol)).toarray(), ncol


def load_mat(fname):
    '''
    Reads a CSR matrix from an .npz file written by assemble.py and returns it as a
    distributed PETSc matrix. The file is memory-mapped, so each rank reads only its own rows.
    '''
    return to_mat(*load_rows(fname))


def load_rows(fname):
    '''
    Reads this rank's rows of the CSR matrix in fname (memory-mapped .npz from assemble.py).
    Returns (n, Istart, Iend, indptr, indices, data), with indptr starting at 0.
    '''
    M = ut.load_npz_mmap(fname)
    n = int(M['shape'][0])
    # rows owned by this rank, same default distribution as PETSc vectors
    Istart, Iend = PETSc.Vec().createMPI(n, comm=PETSc.COMM_WORLD).getOwnershipRange()
    indptr = np.array(M['indptr'][Istart:Iend+1])
    lo, hi = indptr[0], indptr[-1]
    indices = np.array(M['indices'][lo:hi])
    data = np.array(M['data'][lo:hi])
    del M
    return n, Istart, Iend, indptr-lo, indices, data


def to_mat(n, Istart, Iend, indptr, indices, data):
    '''
    Builds a distributed PETSc matrix from this rank's rows, as returned by load_rows.
    '''
    return PETSc.Mat().createAIJ(size=((Iend-Istart, n), (Iend-Istart, n)),
                                 csr=(indptr, indices, data),
                                 comm=PETSc.COMM_WORLD)


# Ruiz pre-scaling of the eigenvalue problem, used when par.prescale = 1 (or None, automatic: see params_default.py).
def ruiz_scaling(Arows, Brows, tau, iters=10):
    '''
    Ruiz row+column equilibration of M = A - tau*B (infinity norm). Each iteration takes
    r_i = sqrt(max_j |M_ij|), c_j = sqrt(max_i |M_ij|) of the current scaled matrix and sets
    M <- diag(1/r) M diag(1/c). Arows and Brows are this rank's rows (from load_rows).
    Returns Dr (this rank's rows) and Dc (all columns, on every rank) such that diag(Dr) M diag(Dc)
    is the scaled matrix. Works on the local rows only; the column maxima are combined with one
    MPI Allreduce per iteration, so memory stays distributed.
    '''
    from mpi4py import MPI
    comm = PETSc.COMM_WORLD.tompi4py()
    n, Istart, Iend = Arows[:3]
    nloc = Iend - Istart
    csr = lambda X: ss.csr_matrix((X[5], X[4], X[3]), shape=(nloc, n))
    M = (csr(Arows) - tau*csr(Brows)).tocsr()
    a0 = np.abs(M.data)
    ptr, cols = M.indptr, M.indices
    rows = np.repeat(np.arange(nloc), np.diff(ptr))
    del M
    nonempty = ptr[1:] > ptr[:-1]
    dr = np.ones(nloc)
    dc = np.ones(n)
    for k in range(iters):
        a = a0*dr[rows]
        a *= dc[cols]
        r = np.zeros(nloc)
        r[nonempty] = np.maximum.reduceat(a, ptr[:-1][nonempty])
        c = np.zeros(n)
        np.maximum.at(c, cols, a)
        comm.Allreduce(MPI.IN_PLACE, c, op=MPI.MAX)
        del a
        r[r == 0] = 1.0  # empty rows/columns are left alone
        c[c == 0] = 1.0
        dr /= np.sqrt(r)
        dc /= np.sqrt(c)
    return dr, dc


def scale_rows(X, dr, dc):
    '''
    In place: this rank's rows X (from load_rows) become diag(dr) X diag(dc).
    '''
    n, Istart, Iend, indptr, indices, data = X
    rows = np.repeat(np.arange(Iend-Istart), np.diff(indptr))
    X[5] = data * (dr[rows] * dc[indices])  # data may be real (B) or complex (A)


def normalise_energy(vecs):
    '''
    In place: scales each eigenvector (one per column) so that its kinetic energy ∫ ½ ρ 𝐮⋅𝐮 dV is 1,
    with KE as spin_doctor computes it (from ricb to rcmb, Gauss-Legendre quadrature, rho0 weight).
    NEW (2026-10-28): with magnetic = 1, KE + ME = 1 instead, ME = Hendrik ∫ ½ 𝐛⋅𝐛 dV over the shell (as conductive_IC: the
    field of a conducting inner core is scaled along, its energy not counted).
    NEW (2026-11-05): with centrifugal = 1, KE is the kinetic energy of the deformed body, ∫ ½ ρ 𝐰⋅M 𝐰 dV (the energy that B
    weights): its metric part comes from utils4pp.centrifugal_terms, computed on rank 0 (it couples the degrees); with
    magnetic = 1 too, ME is that of the field in the deformed fluid (utils4pp.centrifugal_magnetic_energy, rank 0).
    The other fields (thermal, ...) are scaled along. The complex phase is left as SLEPc returns it.
    NEW (2026-11-06): without the flow (hydro = 0) ME + TE = 1 instead, without Hendrik (the Lorentz force is absent, so no
    energy unit links the field to a flow), TE = ½ ∫ p₀ |s|² dV as spin_doctor's; a free-decay mode has one of the two.
    NEW (2026-11-08): and + CE with the composition (compositional = 1), CE = ½ ∫ ρ₀ |c|² dV as spin_doctor's.
    Vectors with zero energy are left unchanged.
    Called on all ranks with the full vecs on each; the l-components are shared among the ranks
    and their energies summed with an MPI Allreduce.
    '''
    import utils4pp as upp
    from mpi4py import MPI
    comm = PETSc.COMM_WORLD.tompi4py()
    rank, size = comm.Get_rank(), comm.Get_size()
    ll = ut.ell(par.m, par.lmax, par.symm)[2]
    t0 = timer()
    H = par.Hendrik if par.hydro else 1.0   # NEW (2026-11-06): ME alone without the flow
    for i in range(vecs.shape[1]):
        f = split_fields(vecs[:, i])
        KE = 0.0
        if par.hydro:
            usol2 = upp.expand_reshape_sol(f['flow'], par.symm)
            KE = upp.kinetic_energy(usol2, par.ricb, ut.rcmb, ll[rank::size])
            if par.centrifugal and rank == 0:  # NEW (2026-11-05): on the grid and the tables (every l) kinetic_energy has just set
                KE += upp.centrifugal_terms(par.ricb, ut.rcmb)[0]
        elif par.thermal:  # NEW (2026-11-06): the entropy "energy" of a run without the flow
            tsol2 = upp.expand_reshape_sol(f['thermal'], par.symm)
            KE = upp.thermal_energy(tsol2, par.ricb, ut.rcmb, ll[rank::size])
            if par.centrifugal and rank == 0:  # its metric part, on the tables thermal_energy has just set
                KE += upp.centrifugal_terms(par.ricb, ut.rcmb)[2]
        if par.compositional and not par.hydro:  # NEW (2026-11-08): the composition's "energy" without the flow
            csol2 = upp.expand_reshape_sol(f['composition'], par.symm)
            KE += upp.composition_energy(csol2, par.ricb, ut.rcmb, ll[rank::size])
            if par.centrifugal and rank == 0:  # its metric part, on the tables composition_energy has just set
                KE += upp.centrifugal_composition_terms(par.ricb, ut.rcmb)[0]
        if par.magnetic:  # NEW (2026-10-28)
            bsol2 = upp.expand_reshape_sol(f['magnetic'], ut.bsymm)
            KE += H * upp.magnetic_energy(bsol2, par.ricb, ut.rcmb, ll[rank::size])
            if par.centrifugal and rank == 0:  # NEW (2026-11-05, phase 1b): the metric part, ME + it = ∫ ½ 𝐛⋅𝐛 dV of the body
                KE += H * upp.centrifugal_magnetic_energy(bsol2, par.ricb, ut.rcmb)
        KE = comm.allreduce(KE, op=MPI.SUM)
        if KE > 0:
            vecs[:, i] /= np.sqrt(KE)
    what = ('KE + ME = 1' if par.magnetic else 'kinetic energy = 1') if par.hydro else \
           ' + '.join(['ME'] * par.magnetic + ['TE'] * par.thermal + ['CE'] * par.compositional) + ' = 1'
    PETSc.Sys.Print('Eigenvectors normalised to', what, 'in', round(timer()-t0, 2), 'seconds')


def split_fields(vec):
    '''
    Splits solution vector(s) vec (one solution per column) into the individual fields,
    in the order the unknowns are stacked in A and B (see ut.sizmat).
    Returns a dict {field name: block of rows}, only for the fields present.
    '''
    blocks = [ ('flow',     2*ut.n * par.hydro),                # NEW (2026-11-06): none with hydro = 0
               ('thermal',  ut.n * par.thermal),
               ('magnetic', 2*ut.n * par.magnetic),     # NEW (2026-10-28): f, g after s (ut.offset)
               ('magnetic_ic', 2*ut.nic),               # NEW (2026-10-28): fic, gic, a conducting inner core
               ('magnetic_mantle', 2*ut.nman),          # NEW (2026-11-06): fm, gm, the resolved mantle
               ('composition', ut.n * ut.compositional),   # NEW (2026-11-08): c, the composition (ut.offset['c'])
               ('rotdyn', 3*ut.rotdyn),                 # NEW (2026-11-06): omega_M, omega_IC, phi, the rotating solids
               ('wobble', ut.wobble) ]                  # NEW (2026-11-09): Mc, the wobble of the mantle
    fields = {}
    offset = 0
    for name, size in blocks:
        if size > 0:
            fields[name] = vec[ offset : offset + size ]
        offset += size
    return fields


def forced_scan(t_start):
    '''
    Frequency scan of the random Reynolds-stress forcing (forcing = 11 with par.rsf_frequencies). For each frequency w
    the forced matrix A - i (w - forcing_frequency) B is factorised once (A.npz is assembled at forcing_frequency,
    B.npz is the mass matrix, not normalised; both from assemble.py) and solved for every column (realisation) of
    B_forced.npz. Appends, as it goes, to
      rsf_spectrum.dat  one row per frequency: w, mean KE over the realisations and its standard error (then, with
                        rsf_split, the same for the kinetic energy below r = rsf_split)
      rsf_ke.dat        one row per frequency: w, the KE of each realisation (then, with rsf_split, each KE below
                        rsf_split)
      rsf_resid.dat     NEW (2026-11-29): one row per realisation: w, the realisation (its column of B_forced.npz, from
                        0), the refinement steps kept in its solution, the smallest correction (below), relative to the
                        x it comes from (0 if none), the relative change of its KE by the kept steps and by the last of
                        them ((KE - KE before)/KE: an estimate of the error of KE when a step is kept, 0 when none is),
                        then the residual of each part of the equations, |b - M x|/| |M| |x| + |b| | over the part's
                        rows (2-norms; |M| the absolute values of the entries), in the order of the header. Each
                        equation (u, v, h, f, g, fic, gic, fm, gm, c: those present) has a part int, its interior rows
                        (those with a time derivative, a non-empty row of B), each times L^3 of its degree (kore divides
                        the rows by L^3, which would hide the high degrees), and a part bcN for each position N of the
                        boundary rows in the blocks of its degrees (one wall condition, all degrees). The residual is
                        relative to the size of the equation's own terms: |b - M x|/|b| is not, and a force small next
                        to those terms (the solar runs) inflates it far above round-off. A small residual does not make
                        an accurate solution when the matrix is ill-conditioned (with a small inner core): the energy
                        budget (rsf_fields) tests the solution.
    Each file gets a '#' line for each scan (np.loadtxt skips it) with nsamp, seed and rsf_split (rsf_resid.dat: also
    the parts and rsf_refine). NEW (2026-11-29): each realisation's solve is refined with the same factorisation,
    x <- x + d, d = (LU)^-1 (b - M x), unless its largest residual is 1e-14 or less. The size of a correction is the
    largest over the sections of |d|/|x0| (2-norms of their coefficients; x0 the unrefined solution). A correction is
    applied if it is the smallest so far (the first finite one always); one that is not is applied on trial, and if the
    next one is not below 3/4 of the smallest either, refinement goes back to the x the smallest correction was computed
    from and stops (so it does on a correction that is not finite, and after a trial at the last step). It also stops
    once a correction is 1e-12 or less, or after rsf_refine steps; each step costs one more back-substitution and the
    products M x and |M| |x|. When refinement converges fast, the smallest correction is about the relative error of the
    solution, or more; it can be far less when refinement converges slowly or not at all. The refined x is the one whose
    KE (and fields, with rsf_fields) are written. KE is spin_doctor's kinetic energy (utils4pp.kinetic_energy). Its mean
    is the two-sided power spectral density of the kinetic energy, so for m != 0 int (mean KE) dw/2pi is the mean
    kinetic energy of the randomly forced flow (kore units); for m = 0 (a real flow, even spectrum) it is twice that.
    Both for the solved symm class only. No fields are written, unless rsf_fields = 1 (NEW 2026-11-29): then the fields
    of all realisations at each w go to rsf_fields/w<w>/, with forced_frequency.dat (w) and a link to bin, where
    spin_doctor.py computes their energy budgets.
    '''
    import os
    import field_io
    import utils4pp as upp
    from mpi4py import MPI
    Print = PETSc.Sys.Print
    comm = PETSc.COMM_WORLD.tompi4py()
    rank, size = comm.Get_rank(), comm.Get_size()

    Arows = load_rows('A.npz')
    Brows = load_rows('B.npz')
    n, Istart, Iend = Arows[:3]
    csr = lambda X: ss.csr_matrix((X[5], X[4], X[3]), shape=(Iend-Istart, n))
    Aloc, Bloc = csr(Arows), csr(Brows)
    del Arows, Brows
    b0, nrhs = load_rhs('B_forced.npz')  # this rank's rows, one realisation per column
    ll = ut.ell(par.m, par.lmax, par.symm)[2]
    rs = getattr(par, 'rsf_split', None)
    freqs = np.atleast_1d(np.asarray(par.rsf_frequencies, dtype=float))
    Print('Frequency scan of the random forcing:', freqs.size, 'frequencies,', nrhs, 'realisations each')
    if rank == 0:   # a header line for each scan: rows of different scans may differ in columns
        for fname, head in (('rsf_spectrum.dat', 'w  mean_KE  stderr' + ('  mean_KE_below_split  stderr' if rs is not None else '')),
                            ('rsf_ke.dat', 'w  KE of each realisation' + ('  then KE below split' if rs is not None else ''))):
            with open(fname, 'a') as f:
                f.write('# %s   (forcing = 11, nsamp %d, seed %d, rsf_split %s)\n' % (head, nrhs, par.rsf_seed, rs))
    keep = getattr(par, 'rsf_fields', 0)
    nref = int(getattr(par, 'rsf_refine', 5))

    # NEW (2026-11-29): the parts of the rows over which rsf_resid.dat takes the residuals. Each equation (section) has
    # a part for its interior rows (those with a time derivative: a non-empty row of B), each multiplied by L^3 of its
    # degree so that all degrees count alike (kore divides every row by L^3), and a part for its boundary rows at each
    # position of the blocks of its degrees (one wall condition, all degrees), unweighted
    lp, lt = ut.ell(par.m, par.lmax, par.symm)[:2]
    lf, lg = ut.ell(par.m, par.lmax, ut.bsymm)[:2] if par.magnetic else (None, None)
    secs = []   # (name, first row, rows, rows per degree, the degrees), in the order of the unknowns (split_fields)
    if par.hydro:
        secs += [ ('u', ut.offset['u'], ut.n, ut.N1, lp), ('v', ut.offset['v'], ut.n, ut.N1, lt) ]
    if par.thermal:
        secs += [ ('h', ut.offset['h'], ut.n, ut.N1, lp) ]
    if par.magnetic:
        secs += [ ('f', ut.offset['f'], ut.n, ut.N1, lf), ('g', ut.offset['g'], ut.n, ut.N1, lg) ]
    if ut.nic:
        secs += [ ('fic', ut.offset['fic'], ut.nic, ut.Nic, lf), ('gic', ut.offset['gic'], ut.nic, ut.Nic, lg) ]
    if ut.nman:
        secs += [ ('fm', ut.offset['fm'], ut.nman, par.N_mantle, lf),
                  ('gm', ut.offset['gm'], ut.nman, par.N_mantle, lg) ]
    if ut.compositional:
        secs += [ ('c', ut.offset['c'], ut.n, ut.N1, lp) ]
    if ut.rotdyn:   # (eigenvalue problems only)
        secs += [ ('rot', ut.offset['rot'], 3, 3, None) ]
    if ut.wobble:   # (eigenvalue problems only)
        secs += [ ('wob', ut.offset['wob'], 1, 1, None) ]
    rows = np.arange(Istart, Iend)
    sec_of = np.full(Iend - Istart, -1)
    pos = np.zeros(Iend - Istart, dtype=int)   # the row's position in the block of its degree
    wgt = np.ones(Iend - Istart)
    for k, (sec, first, nsec, nb, ls) in enumerate(secs):
        on = (rows >= first) & (rows < first + nsec)
        q = rows[on] - first
        sec_of[on], pos[on] = k, q % nb
        if ls is not None:
            wgt[on] = (ls[q // nb]*(ls[q // nb] + 1.))**3
    if comm.allreduce(int(sec_of.min(initial=0) < 0), op=MPI.MAX) or sum(s[2] for s in secs) != n:
        raise RuntimeError('forced_scan: the sections do not cover the rows of A')
    interior = np.asarray(abs(Bloc).sum(axis=1)).ravel() > 0
    wgt[~interior] = 1.
    stride = 1 + comm.allreduce(int(pos[~interior].max(initial=-1)) + 1, op=MPI.MAX)   # interior, then each position
    part = stride*sec_of + np.where(interior, 0, 1 + pos)
    nparts = stride*len(secs)
    nrows_part = np.bincount(part, minlength=nparts)
    comm.Allreduce(MPI.IN_PLACE, nrows_part, op=MPI.SUM)
    present = np.flatnonzero(nrows_part > 0)   # the parts with rows: those that are written
    names = [ secs[p//stride][0] + ('_int' if p % stride == 0 else '_bc%d' % (p % stride - 1)) for p in present ]

    def residuals(j, xv, MA, Mabs, yvec):
        '''this rank's rows of b - M x (x the distributed xv, gathered in vec) and the residual of each part, the same
        numbers on every rank'''
        MA.mult(xv, yvec)
        r = b0[:, j] - yvec.getArray()
        t = Mabs @ np.abs(vec) + np.abs(b0[:, j])
        sums = np.concatenate([np.bincount(part, weights=(wgt*np.abs(r))**2, minlength=nparts),
                               np.bincount(part, weights=(wgt*t)**2, minlength=nparts)])
        comm.Allreduce(MPI.IN_PLACE, sums, op=MPI.SUM)
        comm.Bcast(sums, root=0)   # one value on all ranks, whatever the reduction order: the refinement decides on it
        num, den = sums[:nparts][present], sums[nparts:][present]
        return r, np.sqrt(np.divide(num, den, out=np.zeros_like(num), where=den != 0))   # (a NaN stays a NaN)

    def energies():
        '''KE of the gathered solution vec, and with rsf_split the KE below it (0 without)'''
        usol = upp.expand_reshape_sol(split_fields(vec)['flow'], par.symm)
        e = comm.allreduce(upp.kinetic_energy(usol, par.ricb, ut.rcmb, ll[rank::size]), op=MPI.SUM)
        e_in = 0.
        if rs is not None:
            e_in = comm.allreduce(upp.kinetic_energy(usol, par.ricb, rs, ll[rank::size]), op=MPI.SUM)
        return e, e_in

    def correction(dv, xv):
        '''the 2-norms of the coefficients of the correction dv and of the solution xv (both distributed) in each
        section, the same numbers on every rank'''
        d, xx = dv.getArray(), xv.getArray()
        sums = np.concatenate([np.bincount(sec_of, weights=np.abs(d)**2, minlength=len(secs)),
                               np.bincount(sec_of, weights=np.abs(xx)**2, minlength=len(secs))])
        comm.Allreduce(MPI.IN_PLACE, sums, op=MPI.SUM)
        comm.Bcast(sums, root=0)
        return np.sqrt(sums[:len(secs)]), np.sqrt(sums[len(secs):])

    def relsize(dn, xn):
        '''the largest over the sections of dn/xn (the sections where xn is 0 left out; a NaN stays a NaN)'''
        return np.divide(dn, xn, out=np.zeros_like(dn), where=xn != 0).max(initial=0.)

    if rank == 0:
        with open('rsf_resid.dat', 'a') as f:
            f.write('# w  realisation  refinement_steps  smallest_correction  dKE_refinement  dKE_last_step  then '
                    '|b - M x|/| |M| |x| + |b| | of each part: %s   (int: the interior rows, each times L^3 of its '
                    'degree; bcN: the boundary rows at position N of each degree\'s block; forcing = 11, nsamp %d, '
                    'seed %d, rsf_refine %d)\n' % ('  '.join(names), nrhs, par.rsf_seed, nref))

    vec = np.empty(n, dtype=complex)
    for w in freqs:
        t_w = timer()
        M = (Aloc - 1j*(w - ut.wf)*Bloc).tocsr()
        M.sort_indices()
        MA = to_mat(n, Istart, Iend, M.indptr, M.indices, M.data)
        Mabs = ss.csr_matrix((np.abs(M.data), M.indices, M.indptr), shape=M.shape, copy=False)   # |M|, this rank's rows
        del M   # MA holds it: M x is MA.mult
        x, bvec = MA.createVecs()
        rvec, dvec, xold, yvec = bvec.duplicate(), x.duplicate(), x.duplicate(), bvec.duplicate()
        K = PETSc.KSP()
        K.create(PETSc.COMM_WORLD)
        K.setOperators(MA)
        K.setTolerances(rtol=par.tol,max_it=par.maxit)
        K.setFromOptions()
        tozero, V = PETSc.Scatter.toZero(x)

        def gather(v):   # the distributed vector v on every rank, in vec
            tozero.scatter(v, V)
            if rank == 0:
                vec[:] = V.getArray()
            comm.Bcast(vec, root=0)

        ke = np.zeros(nrhs)
        ke_in = np.zeros(nrhs)
        dke = np.zeros((nrhs, 2))
        res = np.zeros((nrhs, present.size))
        res0 = np.zeros(nrhs)
        steps = np.zeros(nrhs, dtype=int)
        dmin = np.zeros(nrhs)   # the smallest correction, relative to the x it comes from (0 if none)
        VR = np.zeros((n, nrhs), dtype=complex) if keep and rank == 0 else None
        for j in range(nrhs):
            bvec.setValues(range(Istart,Iend), b0[:, j])
            bvec.assemblyBegin()
            bvec.assemblyEnd()
            K.solve(bvec, x)
            gather(x)
            # NEW (2026-11-29): the residual of each part, then iterative refinement with the same factorisation,
            # x <- x + d, d = (LU)^-1 (b - M x), unless the largest residual is 1e-14 or less. The steps are judged by
            # the size of d, not by the residuals: these can stay small while x is far off (an ill-conditioned matrix),
            # and a step that removes most of the error can even raise one of them. The size compared is the largest
            # over the sections of |d|/|x0|, x0 the unrefined solution (relative to the current x, a growing error would
            # hide itself). A correction is applied if it is the smallest so far; one that is not is applied on trial,
            # and if the next one is not below 3/4 of the smallest either (or is not finite), refinement goes back to
            # the x the smallest correction was computed from and stops, as it does after a trial at the last step. It
            # also stops once a correction is 1e-12 or less, or after nref steps. Every rank takes the same decisions
            # (the numbers are broadcast from rank 0). The change of KE by the kept steps, and by the last of them,
            # estimate the error of KE when a step is kept (both are 0 when none is)
            r, eps = residuals(j, x, MA, Mabs, yvec)
            res0[j] = eps.max(initial=0.)
            hist = [energies()]   # KE (and KE below rsf_split) of x and of each refined x after it
            if res0[j] > 1e-14:   # (False for a NaN)
                cbest = np.inf    # the smallest correction so far, relative to x0; xold holds the x it comes from
                trial = False     # whether the last correction applied was not the smallest (applied on trial)
                for k in range(nref):
                    rvec.setValues(range(Istart, Iend), r)
                    rvec.assemblyBegin()
                    rvec.assemblyEnd()
                    K.solve(rvec, dvec)
                    dn, xn = correction(dvec, x)
                    if k == 0:
                        x0n = xn
                    ck = relsize(dn, x0n)
                    if ck < (0.75*cbest if trial else cbest):   # the smallest so far (after a trial: well below it)
                        cbest, trial = ck, False
                        dmin[j] = relsize(dn, xn)
                        x.copy(xold)
                        eps_best, nbest = eps, len(hist)
                    elif trial or not np.isfinite(ck):   # twice not the smallest, or not finite: back to the best x
                        if k > 0:
                            xold.copy(x)
                            gather(x)
                            eps = eps_best
                            del hist[nbest:]
                        break
                    else:
                        trial = True
                    x.axpy(1., dvec)
                    gather(x)
                    r, eps = residuals(j, x, MA, Mabs, yvec)
                    hist.append(energies())
                    if ck <= 1e-12:
                        break
                else:
                    if trial:   # the last correction was applied on trial: back to the best x
                        xold.copy(x)
                        gather(x)
                        eps = eps_best
                        del hist[nbest:]
            steps[j] = len(hist) - 1
            res[j] = eps
            (e, e_in), e0, e_prev = hist[-1], hist[0][0], hist[max(len(hist) - 2, 0)][0]
            ke[j], ke_in[j] = e, e_in
            dke[j] = ((e - e0)/e, (e - e_prev)/e) if e != 0 else (0., 0.)
            if keep and rank == 0:
                VR[:, j] = vec
        tozero.destroy(); V.destroy(); K.destroy(); MA.destroy(); x.destroy(); bvec.destroy(); rvec.destroy()
        dvec.destroy(); xold.destroy(); yvec.destroy()
        del Mabs

        se = lambda a: np.std(a, ddof=1)/np.sqrt(a.size) if a.size > 1 else np.nan
        row = [w, ke.mean(), se(ke)] + ([ke_in.mean(), se(ke_in)] if rs is not None else [])
        if rank == 0:
            with open('rsf_spectrum.dat', 'ab') as f:
                np.savetxt(f, np.array([row]), fmt='%.12e')
            with open('rsf_ke.dat', 'ab') as f:
                np.savetxt(f, np.concatenate([[w], ke] + ([ke_in] if rs is not None else []))[None, :], fmt='%.12e')
            with open('rsf_resid.dat', 'ab') as f:
                np.savetxt(f, np.column_stack([np.full(nrhs, w), np.arange(nrhs), steps, dmin, dke, res]),
                           fmt=['%.12e', '%d', '%d', '%.3e', '%.3e', '%.3e'] + ['%.3e']*present.size)
            if keep:   # NEW (2026-11-29): the fields of this frequency, for spin_doctor (run it in that folder)
                folder = os.path.join('rsf_fields', 'w%+.9e' % w)
                os.makedirs(folder, exist_ok=True)
                for name, blk in split_fields(VR).items():
                    field_io.save(name, blk, par.field_format, folder)
                np.savetxt(os.path.join(folder, 'forced_frequency.dat'), [w], fmt='%.15e')
                if not os.path.lexists(os.path.join(folder, 'bin')):
                    os.symlink(os.path.join('..', '..', 'bin'), os.path.join(folder, 'bin'))
                del VR
        worst = np.unravel_index(np.argmax(np.nan_to_num(res, nan=np.inf)), res.shape) if res.size else (0, 0)
        below = '   below %g: %.6e +- %.1e' % (rs, row[3], row[4]) if rs is not None else ''
        Print('w = %.9e   mean KE %.6e +- %.1e%s   largest equation residual %.1e -> %.1e (%s), %d-%d refinement '
              'steps, smallest correction up to %.1e   (%.1f s)' % (w, row[1], row[2], below, res0.max(),
              res[worst] if res.size else 0., names[worst[1]] if res.size else '-', steps.min(), steps.max(),
              dmin.max(), timer()-t_w))
        if not np.all(np.isfinite(ke)):
            Print('Solver crashed at w = %g, got nan\'s!' % w)

    if rank == 0:
        toc2 = timer()
        print('Solve done in',toc2-t_start,'seconds')
        with open('timing.dat','ab') as dtim:
            np.savetxt(dtim, np.array([toc2-t_start]))
    return 0



def main():

    Print = PETSc.Sys.Print
    rank = PETSc.COMM_WORLD.getRank()
    size = PETSc.COMM_WORLD.getSize()
    opts = PETSc.Options()

    # solver options from parameters.py, unless already given on the command line.
    # eps_/st_ options are for eigenvalue problems, ksp_/pc_/mat_ ones for forced problems
    skip = ('ksp_', 'pc_', 'mat_') if par.forcing == 0 else ('eps_', 'st_')
    for key, val in getattr(par, 'petsc_opts', {}).items():
        if not key.startswith(skip) and not opts.hasName(key):
            opts.setValue(key, val)

    if rank == 0:
        tic = timer()

    # optional Ruiz pre-scaling (par.prescale), eigenvalue problems only
    prescale = getattr(par, 'prescale', 0)
    if prescale is None:  # automatic: Ruiz helps everywhere except thermal runs without entropy diffusion (NEW 2026-11-08:
        # and the composition without its diffusion, the same rows)
        prescale = 0 if ((par.thermal and par.ThermaD == 0) or (par.compositional and par.CompoD == 0)) else 1
    tau = par.rtau + par.itau*1j
    if prescale and par.forcing != 0:
        Print('Note: prescale applies to eigenvalue problems only; not used for this forced problem.')
        prescale = 0
    scan = par.forcing == 11 and getattr(par, 'rsf_frequencies', None) is not None

    # ------------------------------------------------------------------ reads matrix A
    if scan:  # frequency scan of the random forcing: A - i (w - wf) B is built for each w in forced_scan
        return forced_scan(t_start)
    if prescale:  # A and B are read as local rows, rescaled, then built
        t_ps = timer()
        Arows = list(load_rows('A.npz'))
        Brows = list(load_rows('B.npz'))
        dr, dc = ruiz_scaling(Arows, Brows, tau)
        scale_rows(Arows, dr, dc)
        scale_rows(Brows, dr, dc)
        if par.drop_tol > 0:  # drop entries of the scaled A and |tau| B below drop_tol
            for name, X, fac in (('A', Arows, 1.0), ('B', Brows, max(abs(tau), 1.0))):
                rows = np.repeat(np.arange(X[2] - X[1]), np.diff(X[3]))
                keep = np.abs(X[5])*fac >= par.drop_tol
                X[3] = np.r_[0, np.cumsum(np.bincount(rows[keep], minlength=X[2] - X[1]))].astype(X[3].dtype)
                X[4], X[5] = X[4][keep], X[5][keep]
                nnz = PETSc.COMM_WORLD.tompi4py().allreduce(np.array([keep.size, keep.sum()]))
                Print('drop_tol %g: %s nnz %d -> %d' % (par.drop_tol, name, nnz[0], nnz[1]))
        MA = to_mat(*Arows)
        MB = to_mat(*Brows)
        del Arows, Brows, dr
        Print('Ruiz pre-scaling of A - tau*B done in', round(timer()-t_ps, 2), 'seconds '
              '(the residuals printed below are for the scaled problem)')
    else:
        MA = load_mat('A.npz')
    nb_l = MA.getSize()[0]

    if par.forcing == 0: # --------------------------------------------- if eigenvalue problem, reads matrix B

        if not prescale:
            MB = load_mat('B.npz')


        # -------------------------------------------------------------- setup eigenvalue solver
        E = SLEPc.EPS()
        E.create(PETSc.COMM_WORLD)
        E.setOperators(MA,MB)
        E.setProblemType(SLEPc.EPS.ProblemType.GNHEP)
        #E.setDimensions(nev,ncv)
        E.setDimensions(par.nev)
        E.setTolerances(par.tol,par.maxit)

        # 'TM' -> TARGET_MAGNITUDE, 'LR' -> LARGEST_REAL, etc.
        which = { 'L':'LARGEST', 'S':'SMALLEST', 'T':'TARGET' }[par.which_eigenpairs[0]] + '_' + \
                { 'M':'MAGNITUDE', 'R':'REAL', 'I':'IMAGINARY' }[par.which_eigenpairs[1]]
        E.setWhichEigenpairs(getattr(SLEPc.EPS.Which, which))

        E.setTarget(tau)
        E.setFromOptions()
        # done setting up solver

        E.solve() # ---------------------------------------------------- solve and collect solution

        nconv = E.getConverged()

        if nconv > 0:

            v = MA.createVecLeft()
            tozero, V = PETSc.Scatter.toZero(v)  # created once, reused for every eigenvector
            eigval = np.zeros((nconv, 2))        # column 0 real part, column 1 imaginary part
            vecs = np.zeros((nb_l, nconv), dtype=complex) if rank == 0 else None

            for i in range(nconv):
                k = E.getEigenpair(i, v)   # complex scalars, so no separate imaginary vector
                tozero.scatter(v, V)       # gather the eigenvector on rank 0
                eigval[i] = k.real, k.imag
                if rank == 0:
                    vecs[:, i] = V.getArray()

            tozero.destroy(); V.destroy(); v.destroy()

            # every rank gets a copy of the eigenvectors for the energy normalisation
            if rank != 0:
                vecs = np.empty((nb_l, nconv), dtype=complex)
            PETSc.COMM_WORLD.tompi4py().Bcast(vecs, root=0)
            if prescale:  # eigenvectors of the scaled problem -> x = Dc*y
                vecs *= dc[:, None]
            normalise_energy(vecs)  # kinetic energy = 1 for every eigenvector

            if rank == 0:
                fields = split_fields(vecs)  # each column is a solution
                success = nconv

        else:

            if rank == 0:
                success = 0
                print('No converged solution found')
                np.savetxt('no_conv_solution',[0])

        MA.destroy()
        MB.destroy()




    else: # ------------------------------------------------------------ if forced problem, reads forcing vector(s)

        b0, nrhs = load_rhs('B_forced.npz')  # this rank's rows, one right-hand side per column (forcing = 11: rsf_nsamp)
        x, bvec = MA.createVecs()

        #b.set(0)
        Istart,Iend = bvec.getOwnershipRange()

        # -------------------------------------------------------------- setup, solve & collect
        K = PETSc.KSP()
        K.create(PETSc.COMM_WORLD)
        K.setOperators(MA)
        K.setTolerances(rtol=par.tol,max_it=par.maxit)
        K.setFromOptions()

        # solve, one right-hand side after the other: the LU factorisation of the first solve is reused
        tozero, V = PETSc.Scatter.toZero(x)
        VR = np.zeros((nb_l, nrhs), dtype=complex) if rank == 0 else None
        for j in range(nrhs):
            if j == 1:
                t_1 = timer()
            bvec.setValues(range(Istart,Iend), b0[:, j])
            bvec.assemblyBegin()
            bvec.assemblyEnd()
            K.solve(bvec, x)
            tozero.scatter(x, V)  # collect result on rank 0
            if rank == 0:
                VR[:, j] = V.getArray()
        if nrhs > 1:
            Print(nrhs, 'right-hand sides; after the first solve (with the LU factorisation)',
                  round((timer()-t_1)/(nrhs-1), 3), 'seconds per solve')
        del b0

        # cleanup
        tozero.destroy()
        V.destroy()
        K.destroy()
        MA.destroy()
        bvec.destroy()
        x.destroy()

        if rank == 0:

            if np.all(np.isfinite(VR)):
                success = 1 # got actual numbers ... but it could still be a bad solution ;)
                fields = split_fields(VR)
                print('Solution(s) computed')
            else:
                success = 0
                print('Solver crashed, got nan\'s!')
                np.savetxt('no_conv_solution', [0])   # NEW (2026-11-08, from conductive_IC): as for an eigenvalue problem
                # without a converged solution, so that tools/ramp.sh stops

    #PETSc.COMM_WORLD.Barrier()


    # ------------------------------------------------------------------ write solution vector(s) to disk

    if rank == 0:

        if success > 0:

            if par.forcing == 0:
                with open('eigenvalues0.dat','wb') as deig:
                    np.savetxt(deig, eigval)

            # one solution per column, NEW (2026-11-08, from conductive_IC) in the format par.field_format (flow.npy, ..., or
            # real_flow.field, imag_flow.field, ...)
            for name, blk in fields.items():
                ut.save_field(name, blk)

        toc2 = timer()
        print('Solve done in',toc2-t_start,'seconds')
        with open('timing.dat','ab') as dtim:
                    np.savetxt(dtim, np.array([toc2-t_start]))  # total solve time, incl. imports

    # ------------------------------------------------------------------ done
    return 0



if __name__ == "__main__":
    sys.exit(main())


