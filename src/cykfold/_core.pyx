# cython: language_level=3, boundscheck=False, wraparound=False
# cython: cdivision=True, initializedcheck=False, nonecheck=False
"""Cython core of cykfold: a line-by-line port of KFOLD (FORTRAN95).

Every routine mirrors the FORTRAN subroutine of the same name and keeps
its 1-based indices, variable names and order of floating point
operations. Energies are C ``float`` (FORTRAN ``REAL``) and rates C
``double`` (``DOUBLE PRECISION``), so trajectories are bit-identical to
KFOLD for the same seed. The module is compiled with
``-ffp-contract=off`` (see ``setup.py``) so that no multiply-add is
fused.

The public objects are :class:`Engine`, :func:`structure_energy`,
:func:`nucleation_table` and :func:`random_stream`; the Python API in
:mod:`cykfold.kfold` builds on them.
"""

from libc.math cimport exp, log, logf, pow
from libc.stdlib cimport calloc, free, malloc
from libc.string cimport memset

cdef extern from "kfold_params.h":
    const float TSTACK[96]
    const float TSTACKH[96]
    const float TSTACKI[96]
    const float TDANGLE3[24]
    const float TDANGLE5[24]
    const float TINT11[576]
    const float TINT12[2304]
    const float TINT22[9216]
    const float HAIRPIN_INIT[30]
    const float BULGE_INIT[30]
    const float INTERIOR_INIT[30]
    const float ASYMMETRY[4]
    const float TETRALOOP_BONUS[30]
    const char TETRALOOPS[30][7]

cdef extern from "kfold_consts.h":
    const float KF_EM, KF_EH, KF_ES, KF_EAU
    const float KF_C175, KF_SIX, KF_THIRTY, KF_THREE
    const float KF_GGG_BONUS, KF_POLYC_TRI, KF_POLYC_A, KF_POLYC_B

# RNAVar: inverse thermal energy (mol/kcal) and rates (1/us)
cdef double BETA = 0.16225023135094183147e1
cdef double RATEH = 1.0e2
cdef double RATEM = 5.0
cdef double RATED = 5.0

# Extra zeroed slots past n, like KFOLD's fixed-size arrays
cdef int PAD = 4

DEFAULT_SEED = 61928712


# =====================================================================
# Pair tables and small helpers
# =====================================================================

cdef inline int pair_type(int a, int b) noexcept nogil:
    """KFOLD pair class AU=0, CG=1, GC=2, UA=3, GU=4, UG=5, else -1."""
    if a == 1 and b == 4:
        return 0
    if a == 2 and b == 3:
        return 1
    if a == 3 and b == 2:
        return 2
    if a == 4 and b == 1:
        return 3
    if a == 3 and b == 4:
        return 4
    if a == 4 and b == 3:
        return 5
    return -1


cdef inline int iwc(int a, int b) noexcept nogil:
    """1 for Watson-Crick or G-U pairs (``iwc``)."""
    return 1 if pair_type(a, b) >= 0 else 0


cdef inline float eaup(int a, int b) noexcept nogil:
    """Terminal A-U / G-U penalty (``eaup``)."""
    cdef int p = pair_type(a, b)
    if p == 0 or p == 3 or p == 4 or p == 5:
        return KF_EAU
    return 0.0


cdef inline float fmin32(float a, float b) noexcept nogil:
    """FORTRAN ``MIN`` for two ``REAL`` values."""
    return a if a <= b else b


cdef inline float c_log() noexcept nogil:
    """``1.75 / REAL(beta)``, the loop extrapolation constant."""
    return KF_C175 / <float>BETA


cdef inline float multiloop(int ns, int nh, float c) noexcept nogil:
    """Multiloop energy for ``ns`` unpaired and ``nh`` helices."""
    cdef float e, x
    if ns <= 6:
        return KF_EM + KF_ES * <float>ns + KF_EH * <float>nh
    x = <float>ns / KF_SIX
    e = KF_EM + KF_ES * KF_SIX + KF_EH * <float>nh
    return e + c * logf(x)


cdef inline double arrhenius(double dg, double rate) noexcept nogil:
    """``DEXP(-beta * dg) * rate``."""
    cdef double x = BETA * dg
    return exp(-x) * rate


# =====================================================================
# Table lookups: TSTACK(H/I), TDANGLE3/5, TINT11/12/22, TLOOP
# =====================================================================

cdef inline void tstack_tab(const float* tab, int i1, int i2, int i3,
                            int i4, float* e) noexcept nogil:
    cdef int p = pair_type(i1, i2)
    if p >= 0:
        e[0] = e[0] + tab[p * 16 + (i3 - 1) * 4 + (i4 - 1)]


cdef inline void tdangle_tab(const float* tab, int i1, int i2, int i3,
                             float* e) noexcept nogil:
    cdef int p = pair_type(i1, i2)
    if p >= 0:
        e[0] = e[0] + tab[p * 4 + (i3 - 1)]


cdef inline void tint11(int* lst, float* e) noexcept nogil:
    cdef int q = pair_type(lst[4], lst[5])
    cdef int col = 4 * q + (lst[3] - 1)
    cdef int p = pair_type(lst[0], lst[1])
    if p >= 0:
        e[0] = e[0] + TINT11[(p * 4 + (lst[2] - 1)) * 24 + col]


cdef inline void tint12(int* lst, float* e) noexcept nogil:
    cdef int row = 4 * (lst[4] - 1) + (lst[2] - 1)
    cdef int q = pair_type(lst[5], lst[6])
    cdef int col = 4 * q + (lst[3] - 1)
    cdef int p = pair_type(lst[0], lst[1])
    if p >= 0:
        e[0] = e[0] + TINT12[(p * 16 + row) * 24 + col]


cdef inline void tint22(int* lst, float* e) noexcept nogil:
    cdef int q = pair_type(lst[6], lst[7])
    cdef int row = 4 * (lst[2] - 1) + (lst[3] - 1) + 16 * q
    cdef int col = 4 * (lst[4] - 1) + (lst[5] - 1)
    cdef int p = pair_type(lst[0], lst[1])
    if p >= 0:
        e[0] = e[0] + TINT22[(p * 96 + row) * 16 + col]


cdef inline void tloop(int* lst, float* e) noexcept nogil:
    cdef const char* letters = b"ACGU"
    cdef char word[6]
    cdef int k, m, same
    for k in range(6):
        word[k] = 0
        if 1 <= lst[k] <= 4:
            word[k] = letters[lst[k] - 1]
    for m in range(30):
        same = 1
        for k in range(6):
            if TETRALOOPS[m][k] != word[k]:
                same = 0
                break
        if same:
            e[0] = e[0] + TETRALOOP_BONUS[m]


# =====================================================================
# Loop energies: ESTACK, EDANGLE, EHAIR, EBULGE, ELOOP, ESTRUC
# =====================================================================

cdef inline float estack(int* s, int i, int j, int ip,
                         int jp) noexcept nogil:
    """Stack of pair (i, j) on pair (ip, jp) (``ESTACK``)."""
    cdef float es = 0.0
    tstack_tab(TSTACK, s[i], s[j], s[ip], s[jp], &es)
    return es


cdef inline float edangle(int* s, int i, int j, int k,
                          int n) noexcept nogil:
    """Dangle of nucleotide k on pair (i, j) (``EDANGLE``)."""
    cdef float ed = 0.0
    if k < 1 or k > n:
        return ed
    if k == i + 1:
        tdangle_tab(TDANGLE3, s[i], s[j], s[k], &ed)
    if k == j - 1:
        tdangle_tab(TDANGLE5, s[i], s[j], s[k], &ed)
    if k == j + 1:
        tdangle_tab(TDANGLE3, s[j], s[i], s[k], &ed)
    if k == i - 1:
        tdangle_tab(TDANGLE5, s[j], s[i], s[k], &ed)
    return ed


cdef float ehair(int* s, int i, int j) noexcept nogil:
    """Hairpin loop closed by (i, j) (``EHAIR``)."""
    cdef int nl = j - i - 1
    cdef float c = c_log()
    cdef float eh, x
    cdef int k, ic
    cdef int lst[6]

    # Entropic term
    if nl > 30:
        x = <float>nl / KF_THIRTY
        eh = HAIRPIN_INIT[29] + c * logf(x)
    else:
        eh = HAIRPIN_INIT[nl - 1]

    # Terminal mismatch
    if nl > 3:
        tstack_tab(TSTACKH, s[i], s[j], s[i + 1], s[j - 1], &eh)

    # Tetraloop bonus
    if nl == 4:
        for k in range(6):
            lst[k] = s[i + k]
        tloop(lst, &eh)

    # GGG hairpin bonus
    if s[i] == 3 and s[j] == 4:
        ic = 0
        for k in range(max(1, i - 2), i + 1):
            if s[k] == 3:
                ic += 1
        if ic == 3:
            eh = eh - KF_GGG_BONUS

    # Poly-C loop penalty
    ic = 0
    for k in range(i + 1, j):
        if s[k] == 2:
            ic += 1
    if ic == nl:
        if nl == 3:
            eh = eh + KF_POLYC_TRI
        else:
            eh = eh + KF_POLYC_A
            eh = eh + KF_POLYC_B * <float>ic

    # A-U / G-U closing a triloop
    if nl == 3:
        if s[i] == 4:
            eh = eh + KF_EAU
        if s[j] == 4:
            eh = eh + KF_EAU
    return eh


cdef float ebulge(int* s, int i, int j, int ip, int jp) noexcept nogil:
    """Bulge or interior loop between (i, j) and (ip, jp) (``EBULGE``)."""
    cdef int n1 = ip - i - 1
    cdef int n2 = j - jp - 1
    cdef int nt = n1 + n2
    cdef int na = n1 - n2 if n1 >= n2 else n2 - n1
    cdef int imin = n1 if n1 < n2 else n2
    cdef int imax = n1 if n1 > n2 else n2
    cdef float c = c_log()
    cdef float eb = 0.0
    cdef float x
    cdef int ibul, k
    cdef int lst[8]

    # Loop type
    ibul = 6
    if (n1 == 0 and n2 == 1) or (n1 == 1 and n2 == 0):
        ibul = 0
    elif (n1 == 0 and n2 >= 2) or (n1 >= 2 and n2 == 0):
        ibul = 1
    elif n1 == 1 and n2 == 1:
        ibul = 2
    elif n1 == 1 and n2 == 2:
        ibul = 3
    elif n1 == 2 and n2 == 1:
        ibul = 4
    elif n1 == 2 and n2 == 2:
        ibul = 5

    # Entropic term
    if nt > 30:
        x = <float>(<double>(<float>nt) / 30.0)
        x = c * logf(x)
        if ibul <= 1:
            eb = BULGE_INIT[29] + x
        if ibul == 6:
            eb = INTERIOR_INIT[29] + x
    else:
        if ibul <= 1:
            eb = BULGE_INIT[nt - 1]
        if ibul == 6:
            eb = INTERIOR_INIT[nt - 1]

    # Stacking and mismatch terms
    if ibul == 0:
        tstack_tab(TSTACK, s[i], s[j], s[ip], s[jp], &eb)
    elif ibul == 1:
        if s[i] == 4:
            eb = eb + KF_EAU
        if s[j] == 4:
            eb = eb + KF_EAU
        if s[ip] == 4:
            eb = eb + KF_EAU
        if s[jp] == 4:
            eb = eb + KF_EAU
    elif ibul == 2:
        lst[0] = s[i]
        lst[1] = s[j]
        lst[2] = s[i + 1]
        lst[3] = s[j - 1]
        lst[4] = s[ip]
        lst[5] = s[jp]
        tint11(lst, &eb)
    elif ibul == 3:
        lst[0] = s[i]
        lst[1] = s[j]
        lst[2] = s[i + 1]
        lst[3] = s[j - 1]
        lst[4] = s[j - 2]
        lst[5] = s[ip]
        lst[6] = s[jp]
        tint12(lst, &eb)
    elif ibul == 4:
        lst[0] = s[jp]
        lst[1] = s[ip]
        lst[2] = s[jp + 1]
        lst[3] = s[ip - 1]
        lst[4] = s[ip - 2]
        lst[5] = s[j]
        lst[6] = s[i]
        tint12(lst, &eb)
    elif ibul == 5:
        lst[0] = s[i]
        lst[1] = s[j]
        lst[2] = s[i + 1]
        lst[3] = s[j - 1]
        lst[4] = s[ip - 1]
        lst[5] = s[jp + 1]
        lst[6] = s[ip]
        lst[7] = s[jp]
        tint22(lst, &eb)
    else:
        # GAIL rule: 1xn loops use AA mismatches
        lst[2] = s[i + 1]
        lst[3] = s[j - 1]
        if imin == 1 and imax > 2:
            lst[2] = 1
            lst[3] = 1
        tstack_tab(TSTACKI, s[i], s[j], lst[2], lst[3], &eb)
        lst[2] = s[jp + 1]
        lst[3] = s[ip - 1]
        if imin == 1 and imax > 2:
            lst[2] = 1
            lst[3] = 1
        tstack_tab(TSTACKI, s[jp], s[ip], lst[2], lst[3], &eb)

    # Asymmetry penalty
    if ibul == 6:
        k = 4
        if n1 < k:
            k = n1
        if n2 < k:
            k = n2
        x = <float>na * ASYMMETRY[k - 1]
        eb = eb + fmin32(x, KF_THREE)
    return eb


cdef float eloop(int* s, int* b, int i, int j, int n) noexcept nogil:
    """Loop closed by (i, j); exterior loop is i=n, j=1 (``ELOOP``)."""
    cdef float el = 0.0
    cdef float c = c_log()
    cdef float e3, e5, ed, x
    cdef int nh = 0
    cdef int ns = 0
    cdef int iloop = 1 if i < j else 0
    cdef int ks = i if i < j else j
    cdef int ke = i if i > j else j
    cdef int k, ip, jp, kp, ilast

    # Count helices and unpaired nucleotides
    k = ks
    while k <= ke:
        if b[k] == 0:
            ns += 1
        if b[k] > k:
            nh += 1
            if iloop == 0 or k != ks:
                k = b[k]
        k += 1

    # Loop energy by type
    if nh == 1 and iloop == 1:
        el = ehair(s, i, j)
    elif nh == 2 and iloop == 1:
        ip = i + 1
        while b[ip] == 0:
            ip += 1
        jp = b[ip]
        el = ebulge(s, i, j, ip, jp)
    else:
        e3 = 0.0
        if iloop == 0:
            k = ks
            ilast = 0
        else:
            ip = i
            jp = b[i]
            k = ip + 1
            ilast = k
            if k >= 1 and k <= n and b[k] == 0:
                e3 = edangle(s, ip, jp, k, n)
            if ns <= 6:
                el = KF_EM + KF_ES * <float>ns + KF_EH * <float>nh
            else:
                x = <float>ns / KF_SIX
                el = KF_EM + KF_ES * KF_SIX + KF_EH * <float>nh
                el = el + c * logf(x)

        # Dangles and terminal penalties of each branch
        while k <= ke:
            if b[k] != 0:
                ip = k
                jp = b[k]
                kp = ip - 1
                e5 = 0.0
                if kp >= 1 and kp <= n and b[kp] == 0:
                    e5 = edangle(s, ip, jp, kp, n)
                if ilast == kp:
                    ed = fmin32(e3, e5)
                else:
                    ed = e3 + e5
                el = el + ed + eaup(s[ip], s[jp])
                kp = jp + 1
                ilast = kp
                e3 = 0.0
                if kp >= 1 and kp <= n and b[kp] == 0:
                    e3 = edangle(s, ip, jp, kp, n)
                if k != ke:
                    k = b[k]
            k += 1
        if iloop == 0:
            el = el + e3
    return el


cdef float estruc(int* s, int* b, int n) noexcept nogil:
    """Free energy of a whole structure (``ESTRUC``)."""
    cdef float e = 0.0
    cdef int* loops = <int*>malloc((n + 2) * sizeof(int))
    cdef int nl, il, i, j, ip, jp

    # Find loops
    nl = 1
    loops[1] = n
    for i in range(1, n + 1):
        j = b[i]
        if j > i and b[i + 1] != j - 1:
            nl += 1
            loops[nl] = i

    # Loop energies plus the stacks leading into each loop
    for il in range(1, nl + 1):
        i = loops[il]
        j = b[i]
        if i == n:
            j = 1
        e = e + eloop(s, b, i, j, n)
        ip = i - 1
        jp = j + 1
        if ip < 1 or jp > n or i > j:
            continue
        while b[ip] == jp:
            e = e + estack(s, ip, jp, i, j)
            i = ip
            j = jp
            ip -= 1
            jp += 1
            if ip < 1 or jp > n:
                break
    free(loops)
    return e


# =====================================================================
# RNA_STRUC and the kinetics (CLASS_RNAFOLD)
# =====================================================================

cdef struct Rna:
    int n
    int nl
    int nsum
    int* iseq
    int* ibsp
    int* link
    int* loops
    int* nhlx
    int* nsgl
    double* psum
    double* ptot
    double* wrk1
    double* wrk2
    double* pnuc


cdef void setupnuc(double* pnuc, int n) noexcept nogil:
    """Nucleation rate by loop size, worm-like chain (``SETUPNUC``)."""
    cdef double c = 0.1785714290
    cdef double c2 = 3.9274668195e2
    cdef double xp = 4.0
    cdef double x, xi, e
    cdef int i
    for i in range(5, n + 1):
        x = c * <double>(i - 1)
        xi = 1.0 / x
        if x <= xp:
            e = -7.0270 * xi + 0.4920 * x
            x = 84.90 * pow(xi, 5.50)
            x = c2 * x / BETA
            pnuc[i] = x * exp(e)
        else:
            x = xi * xi
            e = 1.0 - 0.6250 * xi - 0.12343750 * x
            x = c2 * x / BETA
            pnuc[i] = x * e


cdef void loop_resum(Rna* r, int indx) noexcept nogil:
    """Update the partial sum tree for loop ``indx`` (``LOOP_RESUM``)."""
    cdef int nsum = r.nsum
    cdef int n = 1
    cdef int n1 = 2
    cdef int n2 = 4
    cdef int i, j, k
    if indx % 2 == 1:
        i = indx
    else:
        i = indx - 1
    r.psum[i] = r.ptot[i] + r.ptot[i + 1]
    while n1 < nsum:
        i = (i / n2) * n2 + n1
        j = i - n
        k = i + n
        r.psum[i] = r.psum[j] + r.psum[k]
        n = n1
        n1 = n2
        n2 = 2 * n2


cdef void loop_init(Rna* r) noexcept nogil:
    """Find all loops and compute every rate (``LOOP_INIT``)."""
    cdef int n = r.n
    cdef int i, j, ip, jp, kp, ks, ke, nh, ns, nl, nsum
    cdef size_t per_nt = (n + PAD + 1) * sizeof(int)
    cdef size_t per_nt_d = (n + PAD + 1) * sizeof(double)
    cdef size_t per_loop_d = (2 * n + 17) * sizeof(double)

    memset(r.link, 0, per_nt)
    memset(r.loops, 0, per_nt)
    memset(r.nhlx, 0, per_nt)
    memset(r.nsgl, 0, per_nt)
    memset(r.wrk1, 0, per_nt_d)
    memset(r.wrk2, 0, per_nt_d)
    memset(r.psum, 0, per_loop_d)
    memset(r.ptot, 0, per_loop_d)

    # Find loops
    nl = 1
    r.loops[1] = n
    for i in range(1, n + 1):
        j = r.ibsp[i]
        if j > i:
            ip = i + 1
            jp = j - 1
            if r.ibsp[ip] != jp:
                nl += 1
                r.loops[nl] = i
    r.nl = nl

    # Make links
    for i in range(1, nl + 1):
        ip = r.loops[i]
        jp = r.ibsp[ip]
        if ip == n:
            jp = 1
        r.link[ip] = i
        if ip < jp:
            ks = ip + 1
            ke = jp
            nh = 1
            ns = 0
        else:
            ks = jp
            ke = ip
            nh = 0
            ns = 0
        kp = ks
        while kp <= ke:
            if r.ibsp[kp] > kp:
                nh += 1
            if r.ibsp[kp] == 0:
                ns += 1
            if r.ibsp[kp] > kp:
                kp = r.ibsp[kp]
                r.link[kp] = i
            else:
                kp += 1
        r.nhlx[i] = nh
        r.nsgl[i] = ns

    # Size of the partial sum table
    nsum = 2
    while nsum < nl:
        nsum = 2 * nsum
    r.nsum = nsum

    # Reactions for every loop
    for i in range(1, nl + 1):
        loop_reac(r, i)


cdef void helx_reac(Rna* r, int i) noexcept nogil:
    """Opening rates inside the helix holding ``i`` (``HELX_REAC``)."""
    cdef int jp = i
    cdef int ip = r.ibsp[jp]
    cdef int ke, indx
    cdef double x, dg, atot
    if ip < jp:
        jp = ip
    while r.link[jp] == 0:
        jp += 1
    indx = r.link[jp]

    # Open base pairs inside the helix
    ke = r.ibsp[jp]
    ip = r.ibsp[jp]
    atot = r.wrk1[jp]
    if r.link[ke] == 0:
        ip += 1
        jp -= 1
        while r.link[ip] == 0:
            dg = deltag_hi(r, ip, jp) / 2.0
            x = arrhenius(dg, RATEH)
            r.wrk1[ip] = x
            r.wrk1[jp] = 0.0
            r.wrk2[ip] = 0.0
            r.wrk2[jp] = 0.0
            atot = atot + x
            ip += 1
            jp -= 1
    r.ptot[indx] = atot
    loop_resum(r, indx)


cdef void loop_reac(Rna* r, int indx) noexcept nogil:
    """Recompute every reaction rate in loop ``indx`` (``LOOP_REAC``)."""
    cdef int i = r.loops[indx]
    cdef int j = r.ibsp[i]
    cdef int n = r.n
    cdef int nh, ns, nt, iloop, ks, ke, k, icnt
    cdef int ll, lmx, kp, ip, jp, is_, js, icase, mh, ms, mt
    cdef double x, dg, atot, rate

    if i == n:
        j = 1
    nh = r.nhlx[indx]
    ns = r.nsgl[indx]
    nt = ns + 2 * nh

    # Internal loop iloop = 1, external loop iloop = 0
    iloop = 1 if i < j else 0
    if iloop == 1:
        ks = i + 1
        ke = j
    else:
        ks = j
        ke = i

    atot = 0.0
    k = ks
    icnt = 0
    while k <= ke:

        # Nucleation events
        if r.ibsp[k] == 0:
            r.wrk1[k] = 0.0
            r.wrk2[k] = 0.0
            x = 0.0
            ll = 2
            lmx = nt / 2 + 1
            if nt % 2 == 0 and icnt + 1 > lmx - 1:
                lmx = lmx - 1
            if iloop == 0:
                lmx = nt - icnt
            kp = k + 1
            is_ = r.iseq[k]
            while ll <= lmx:
                if r.ibsp[kp] == 0:
                    js = r.iseq[kp]
                    if ll > 4 and iwc(is_, js) == 1:
                        x = x + r.pnuc[ll]
                else:
                    ll += 1
                    kp = r.ibsp[kp]
                ll += 1
                kp += 1
            r.wrk1[k] = x
            atot = atot + x

        # Helix events
        if r.ibsp[k] > 0:
            ip = k
            jp = r.ibsp[k]
            r.wrk1[jp] = 0.0
            r.wrk2[ip] = 0.0
            if r.link[ip] == 0:
                r.wrk1[ip] = 0.0
                r.wrk2[jp] = 0.0

            # Helix extension
            icase = 0
            if (ip > 1 and jp < n and (nh > 1 or ns > 4)
                    and r.ibsp[ip - 1] == 0 and r.ibsp[jp + 1] == 0):
                if iwc(r.iseq[ip - 1], r.iseq[jp + 1]) == 1:
                    icase = 1
                    if iloop == 1:
                        if nh == 2 and ns == 2:
                            icase = 2
                            if k == ke:
                                icase = 0
                        elif k == ke:
                            icase = 3
            if icase > 0:
                dg = deltag_he(r, ip, jp) / 2.0
                x = arrhenius(dg, RATEH)
                r.wrk2[ip] = x
                atot = atot + x

            # Helix retraction
            icase = 0
            rate = 0.0
            if ip != n and jp != 1:
                if r.ibsp[ip + 1] == jp - 1:
                    icase = 1
                    if iloop == 1 and k == ke:
                        icase = 2
                    rate = RATEH
                elif iloop == 0 or k != ke:
                    icase = 3
                    ll = r.link[ip]
                    mh = r.nhlx[ll]
                    ms = r.nsgl[ll]
                    mt = ms + 2 * mh
                    if iloop == 1:
                        ll = nt if nt < mt else mt
                    else:
                        ll = mt
                    rate = r.pnuc[ll]
            if icase > 0:
                dg = deltag_hr(r, ip, jp)
                if icase != 3:
                    dg = dg / 2.0
                x = arrhenius(dg, rate)
                if icase == 2:
                    r.wrk1[ip] = x
                else:
                    r.wrk1[jp] = x
                atot = atot + x

            # Helix morphing
            icase = 0
            if (iloop == 0 or nh > 2) and ip > 1 and jp < n:
                if iwc(r.iseq[ip - 1], r.iseq[jp + 1]) == 1:
                    icase = 1
                is_ = r.ibsp[ip - 1]
                js = r.ibsp[jp + 1]
                if is_ != 0 and r.link[is_] != 0:
                    icase = 0
                if js != 0 and r.link[jp + 1] != 0:
                    icase = 0
                if is_ == 0 and js == 0:
                    icase = 0
            if icase > 0:
                dg = deltag_hm(r, ip, jp) / 2.0
                atot = atot + arrhenius(dg, RATEM)

            # Defect diffusion: push
            icase = 0
            if r.link[ip] == 0:
                icase = 2
                if iloop == 1:
                    if nh == 2 and ns == 1:
                        icase = 3
                    if nh == 1 and ns == 3:
                        icase = 0
            elif iloop == 0 or k != ke:
                icase = 1
                if iloop == 1 and nh == 2 and ns == 1:
                    icase = 4
            if icase > 0:
                kp = ip - 1
                if (kp >= 1 and r.ibsp[kp] == 0
                        and iwc(r.iseq[kp], r.iseq[jp]) == 1):
                    dg = deltag_hd(r, ip, jp, kp) / 2.0
                    atot = atot + arrhenius(dg, RATED)
                kp = jp + 1
                if (kp <= n and r.ibsp[kp] == 0
                        and iwc(r.iseq[ip], r.iseq[kp]) == 1):
                    dg = deltag_hd(r, ip, jp, kp) / 2.0
                    atot = atot + arrhenius(dg, RATED)

            # Defect diffusion: pull
            icase = 0
            if r.link[ip] != 0 and (iloop == 0 or k != ke):
                ll = r.link[ip]
                mh = r.nhlx[ll]
                ms = r.nsgl[ll]
                icase = 1
                if mh == 1 and ms == 3:
                    icase = 0
                if mh == 2 and ms == 1:
                    icase = 4
            if icase > 0:
                kp = ip + 1
                if (r.ibsp[kp] == 0
                        and iwc(r.iseq[kp], r.iseq[jp]) == 1):
                    dg = deltag_hd(r, ip, jp, kp) / 2.0
                    atot = atot + arrhenius(dg, RATED)
                kp = jp - 1
                if (r.ibsp[kp] == 0
                        and iwc(r.iseq[ip], r.iseq[kp]) == 1):
                    dg = deltag_hd(r, ip, jp, kp) / 2.0
                    atot = atot + arrhenius(dg, RATED)

            # Save loop reaction rate
            if iloop == 1:
                r.wrk1[i] = atot

            # Open base pairs inside the closing helix
            if r.link[ip] == 0 and iloop == 1 and k == ke:
                is_ = ip + 1
                js = jp - 1
                while r.link[is_] == 0:
                    dg = deltag_hi(r, is_, js) / 2.0
                    x = arrhenius(dg, RATEH)
                    r.wrk1[is_] = x
                    r.wrk1[js] = 0.0
                    r.wrk2[is_] = 0.0
                    r.wrk2[js] = 0.0
                    atot = atot + x
                    is_ += 1
                    js -= 1

            if k != ke:
                k = r.ibsp[k]
                icnt += 1

        k += 1
        icnt += 1

    r.ptot[indx] = atot
    loop_resum(r, indx)


# ---------------------------------------------------------------------
# Loop table maintenance shared by LOOP_FIRE
# ---------------------------------------------------------------------

cdef void copy_last_loop(Rna* r, int dst, int nl) noexcept nogil:
    """Move loop ``nl`` into slot ``dst`` and relink its nucleotides."""
    cdef int kp, ll
    if dst == nl:
        return
    r.loops[dst] = r.loops[nl]
    r.nhlx[dst] = r.nhlx[nl]
    r.nsgl[dst] = r.nsgl[nl]
    r.ptot[dst] = r.ptot[nl]
    loop_resum(r, dst)
    kp = r.loops[nl]
    r.link[kp] = dst
    ll = kp + 1
    while ll < r.ibsp[kp]:
        if r.link[ll] == nl:
            r.link[ll] = dst
        if r.ibsp[ll] > ll:
            ll = r.ibsp[ll]
        else:
            ll += 1


cdef void drop_last_loop(Rna* r, int nl, int* nsum) noexcept nogil:
    """Clear loop ``nl`` and shrink the partial sum tree if possible."""
    r.loops[nl] = 0
    r.nhlx[nl] = 0
    r.nsgl[nl] = 0
    r.ptot[nl] = 0.0
    loop_resum(r, nl)
    r.nl = nl - 1
    if nsum[0] > 2 and r.nl <= nsum[0] / 2:
        nsum[0] = nsum[0] / 2
        r.nsum = nsum[0]
        r.psum[nsum[0]] = 0.0


cdef inline void reac_or_helx(Rna* r, int jndx, int pos) noexcept nogil:
    """``LOOP_REAC(jndx)`` if ``jndx != 0`` else ``HELX_REAC(pos)``."""
    if jndx == 0:
        helx_reac(r, pos)
    else:
        loop_reac(r, jndx)


cdef void fire_nucleation(Rna* r, int indx, int j, int k, int kp,
                          int nh, int ns, int iloop, int nl,
                          int nsum) noexcept nogil:
    """Form pair (k, kp), splitting loop ``indx`` in two."""
    cdef int mh, ms, ip, jp, jndx, kndx
    nl = nl + 1
    r.ibsp[k] = kp
    r.ibsp[kp] = k
    r.nl = nl
    if nl > nsum:
        r.nsum = 2 * nsum
    if k < kp:
        r.loops[nl] = k
        r.link[k] = nl
        r.link[kp] = indx
    else:
        r.loops[nl] = kp
        r.link[k] = indx
        r.link[kp] = nl

    # Fix links in the new loop
    mh = 1
    ms = 0
    ip = k if k < kp else kp
    jp = ip + 1
    jndx = r.link[ip]
    while jp < r.ibsp[ip]:
        if r.link[jp] == indx:
            r.link[jp] = jndx
        if r.ibsp[jp] > jp:
            mh += 1
        if r.ibsp[jp] == 0:
            ms += 1
        if r.ibsp[jp] > jp:
            jp = r.ibsp[jp]
        else:
            jp += 1
    r.nhlx[indx] = nh - mh + 2
    r.nsgl[indx] = ns - ms - 2
    r.nhlx[jndx] = mh
    r.nsgl[jndx] = ms
    loop_reac(r, indx)
    loop_reac(r, jndx)

    # Recalculate the lower loop
    kndx = r.link[j] if iloop == 1 else 0
    if kndx != 0:
        loop_reac(r, kndx)


cdef void fire_morph(Rna* r, int indx, int i, int j, int k, int ke,
                     int ip, int jp, int iloop, int ns) noexcept nogil:
    """Helix (ip, jp) morphs onto (ip-1, jp+1)."""
    cdef int is_ = r.ibsp[ip - 1]
    cdef int js = r.ibsp[jp + 1]
    cdef int jndx, kndx
    if is_ != 0:
        r.ibsp[is_] = 0
        r.link[ip - 1] = 0
        r.link[ip - 2] = indx
        if iloop == 1 and is_ == ke:
            r.loops[indx] = ip - 2
    if js != 0:
        r.ibsp[js] = 0
        r.link[js] = 0
        r.link[js - 1] = indx
        if iloop == 1 and js == i:
            r.loops[indx] = js - 1
    if is_ != 0 and js != 0:
        ns = ns + 2
        r.nsgl[indx] = ns

    # Adjust base pairs and links
    r.ibsp[ip - 1] = jp + 1
    r.ibsp[jp + 1] = ip - 1
    r.link[jp + 1] = r.link[jp]
    r.link[jp] = 0
    if iloop == 1 and k == ke:
        r.loops[indx] = jp + 1

    # Recalculate main loop, the helix above and side loops
    loop_reac(r, indx)
    jndx = r.link[ip]
    reac_or_helx(r, jndx, ip)
    if is_ != 0:
        jndx = r.link[is_ + 1]
        reac_or_helx(r, jndx, is_ + 1)
    if js != 0:
        jndx = r.link[jp + 2]
        reac_or_helx(r, jndx, jp + 2)
    kndx = r.link[j] if iloop == 1 else 0
    if kndx != 0:
        loop_reac(r, kndx)


cdef void fire_diffusion(Rna* r, int indx, int i, int j, int k, int ke,
                         int ip, int jp, int kp, int icase, int iloop,
                         int ns, int nl, int nsum) noexcept nogil:
    """Defect diffusion: pair (ip, jp) becomes (kp, jp) or (ip, kp)."""
    cdef int jndx, kndx

    # Adjust base pairs
    if kp == ip + 1 or kp == ip - 1:
        r.ibsp[ip] = 0
        r.ibsp[jp] = kp
        r.ibsp[kp] = jp
    else:
        r.ibsp[ip] = kp
        r.ibsp[jp] = 0
        r.ibsp[kp] = ip

    if icase == 1:
        # Shift a nucleotide between this loop and the one above
        jndx = r.link[ip]
        if kp == ip + 1 or kp == ip - 1:
            r.loops[jndx] = kp
            r.link[kp] = r.link[ip]
            r.link[ip] = 0
        else:
            r.link[kp] = r.link[jp]
            r.link[jp] = 0
        if kp == ip + 1 or kp == jp - 1:
            r.nsgl[indx] = r.nsgl[indx] + 1
            r.nsgl[jndx] = r.nsgl[jndx] - 1
        else:
            r.nsgl[indx] = r.nsgl[indx] - 1
            r.nsgl[jndx] = r.nsgl[jndx] + 1
        loop_reac(r, indx)
        loop_reac(r, jndx)
        kndx = r.link[j] if iloop == 1 else 0
        if kndx != 0:
            loop_reac(r, kndx)

    elif icase == 2:
        # Add a loop (a bulge forms inside the helix)
        nl = nl + 1
        r.nl = nl
        r.link[jp - 1] = nl
        if nl > nsum:
            r.nsum = 2 * nsum
        if kp == jp + 1:
            r.link[ip] = nl
            r.link[jp + 1] = r.link[jp]
            r.link[jp] = 0
        else:
            r.link[kp] = nl
        if iloop == 1 and k == ke:
            r.loops[nl] = i - 1
            if kp == jp + 1:
                r.loops[indx] = i + 1
        elif kp == ip - 1:
            r.loops[nl] = kp
        else:
            r.loops[nl] = ip
        r.nsgl[indx] = ns - 1
        r.nhlx[nl] = 2
        r.nsgl[nl] = 1
        loop_reac(r, indx)
        loop_reac(r, nl)

        # Recalculate upper and lower loops
        jndx = r.link[ip + 1]
        if jndx != 0:
            loop_reac(r, jndx)
        if (iloop == 0 or k != ke) and jndx == 0:
            helx_reac(r, ip + 1)
        kndx = r.link[j] if iloop == 1 else 0
        if kndx != 0:
            loop_reac(r, kndx)

    elif icase == 3:
        # Move a bulge loop along the helix
        r.link[jp - 1] = r.link[jp]
        r.link[jp] = 0
        if kp == jp + 1:
            r.link[ip] = r.link[ip - 1]
            r.link[ip - 1] = 0
        else:
            r.link[ip - 1] = r.link[ip - 2]
            r.link[ip - 2] = 0
        if k == ke:
            r.loops[indx] = i - 1
            kndx = r.link[ip + 1]
            jndx = 0
            if kp == ip - 1:
                jndx = r.link[i + 1]
            if kp == jp + 1:
                jndx = r.link[i + 2]
            if jndx == 0:
                helx_reac(r, j - 1)
        else:
            r.loops[indx] = i + 1
            jndx = r.link[ip + 1]
            kndx = r.link[j]
            if jndx == 0:
                helx_reac(r, ip + 1)
        loop_reac(r, indx)
        if jndx != 0:
            loop_reac(r, jndx)
        if kndx != 0:
            loop_reac(r, kndx)

    elif icase == 4:
        # Delete a loop (a bulge closes up)
        if kp == ip + 1:
            jndx = r.link[ip]
            r.nsgl[indx] = r.nsgl[indx] + 1
            r.link[ip] = 0
            r.link[jp - 1] = 0
            loop_reac(r, indx)
            kndx = r.link[ip + 2]
            if kndx != 0:
                loop_reac(r, kndx)
            if kndx == 0:
                helx_reac(r, ip + 2)
            kndx = r.link[j] if iloop == 1 else 0
            if kndx != 0:
                loop_reac(r, kndx)
        elif kp == jp - 1:
            jndx = r.link[ip]
            r.nsgl[indx] = r.nsgl[indx] + 1
            r.link[jp - 1] = r.link[jp]
            r.link[ip] = 0
            r.link[jp] = 0
            r.link[jp - 2] = 0
            loop_reac(r, indx)
            kndx = r.link[ip + 1]
            if kndx != 0:
                loop_reac(r, kndx)
            if kndx == 0:
                helx_reac(r, ip + 1)
            kndx = r.link[j] if iloop == 1 else 0
            if kndx != 0:
                loop_reac(r, kndx)
        else:
            jndx = r.link[ip]
            kndx = r.link[j]
            r.nsgl[jndx] = r.nsgl[jndx] + 1
            r.link[i] = 0
            r.link[jp] = 0
            if kp == ip - 1:
                r.loops[jndx] = ip - 1
                r.link[ip - 1] = r.link[ip]
                r.link[ip] = 0
            loop_reac(r, jndx)
            if kndx != 0:
                loop_reac(r, kndx)
            jndx = indx

        # Delete loop jndx by moving loop nl into its slot
        copy_last_loop(r, jndx, nl)
        drop_last_loop(r, nl, &nsum)


cdef void loop_fire(Rna* r, int indx, double amax) noexcept nogil:
    """Fire the reaction in loop ``indx`` where the running sum of
    rates reaches ``amax`` and update affected loops (``LOOP_FIRE``)."""
    cdef int i = r.loops[indx]
    cdef int j = r.ibsp[i]
    cdef int n = r.n
    cdef int nl = r.nl
    cdef int nsum = r.nsum
    cdef int nh, ns, nt, iloop, ks, ke, k, icnt
    cdef int ll, lmx, ip, jp, is_, js, icase, mh, ms
    cdef int jndx, kndx, jumped
    cdef int kp = 0
    cdef double atot, dg

    if i == n:
        j = 1
    nh = r.nhlx[indx]
    ns = r.nsgl[indx]
    nt = ns + 2 * nh
    iloop = 1 if i < j else 0
    if iloop == 1:
        ks = i + 1
        ke = j
    else:
        ks = j
        ke = i

    atot = 0.0
    k = ks
    icnt = 0
    while k <= ke:

        # Nucleation events
        if r.ibsp[k] == 0:
            if atot + r.wrk1[k] >= amax:
                ll = 2
                lmx = nt / 2 + 1
                if nt % 2 == 0 and icnt + 1 > lmx - 1:
                    lmx = lmx - 1
                if iloop == 0:
                    lmx = nt - icnt
                kp = k + 1
                is_ = r.iseq[k]
                while ll <= lmx:
                    if r.ibsp[kp] == 0:
                        js = r.iseq[kp]
                        if ll > 4 and iwc(is_, js) == 1:
                            atot = atot + r.pnuc[ll]
                            if atot >= amax:
                                fire_nucleation(r, indx, j, k, kp, nh,
                                                ns, iloop, nl, nsum)
                                return
                    else:
                        ll += 1
                        kp = r.ibsp[kp]
                    ll += 1
                    kp += 1
            atot = atot + r.wrk1[k]

        # Helix events
        if r.ibsp[k] > 0:
            ip = k
            jp = r.ibsp[k]

            # Helix extension
            icase = 0
            if (ip > 1 and jp < n and (nh > 1 or ns > 4)
                    and r.ibsp[ip - 1] == 0 and r.ibsp[jp + 1] == 0
                    and iwc(r.iseq[ip - 1], r.iseq[jp + 1]) == 1):
                icase = 1
                if iloop == 1:
                    if nh == 2 and ns == 2:
                        icase = 2
                        if k == ke:
                            icase = 0
                    elif k == ke:
                        icase = 3
            if icase > 0:
                atot = atot + r.wrk2[ip]
                if atot >= amax:
                    jndx = 0
                    if icase == 1:
                        jndx = r.link[ip]
                        r.nsgl[indx] = ns - 2
                    elif icase == 2:
                        jndx = r.link[i + 2]
                        if jndx == nl:
                            jndx = indx
                        copy_last_loop(r, indx, nl)
                        r.link[i] = 0
                        r.link[j - 2] = 0
                        drop_last_loop(r, nl, &nsum)
                    elif icase == 3:
                        r.loops[indx] = jp + 1
                        r.nsgl[indx] = ns - 2

                    # Adjust base pairs and links
                    r.ibsp[ip - 1] = jp + 1
                    r.ibsp[jp + 1] = ip - 1
                    r.link[jp + 1] = r.link[jp]
                    r.link[jp] = 0

                    # Recalculate main, upper and lower loops
                    if icase != 2:
                        loop_reac(r, indx)
                    if icase != 3:
                        reac_or_helx(r, jndx, ip)
                    kndx = r.link[j] if iloop == 1 else 0
                    if kndx != 0:
                        loop_reac(r, kndx)
                    return

            # Helix retraction
            icase = 0
            mh = 0
            ms = 0
            if ip != n and jp != 1:
                if r.ibsp[ip + 1] == jp - 1:
                    icase = 1
                    if iloop == 1 and k == ke:
                        icase = 2
                elif iloop == 0 or k != ke:
                    ll = r.link[ip]
                    mh = r.nhlx[ll]
                    ms = r.nsgl[ll]
                    icase = 3
            if icase > 0:
                if icase == 2:
                    atot = atot + r.wrk1[ip]
                else:
                    atot = atot + r.wrk1[jp]
                if atot >= amax:
                    r.ibsp[ip] = 0
                    r.ibsp[jp] = 0
                    if icase == 1:
                        r.nsgl[indx] = ns + 2
                        r.link[jp - 1] = r.link[jp]
                        if jp != n:
                            r.link[jp] = 0
                        loop_reac(r, indx)
                        jndx = r.link[ip + 1]
                        kndx = r.link[j] if iloop == 1 else 0
                        reac_or_helx(r, jndx, ip + 1)
                        if kndx != 0:
                            loop_reac(r, kndx)
                    elif icase == 2:
                        r.nsgl[indx] = ns + 2
                        r.loops[indx] = jp - 1
                        r.link[jp - 1] = r.link[jp]
                        if jp != n:
                            r.link[jp] = 0
                        loop_reac(r, indx)
                        kndx = r.link[ip + 1]
                        if kndx != 0:
                            loop_reac(r, kndx)
                    else:
                        # Merge the loop above into this one
                        r.nhlx[indx] = nh + mh - 2
                        r.nsgl[indx] = ns + ms + 2
                        jndx = r.link[ip]
                        ll = ip + 1
                        while ll < jp:
                            if r.link[ll] == jndx:
                                r.link[ll] = indx
                            if r.ibsp[ll] > ll:
                                ll = r.ibsp[ll]
                            else:
                                ll += 1
                        copy_last_loop(r, jndx, nl)
                        if indx != nl:
                            jndx = indx
                        r.link[ip] = 0
                        if jp != n:
                            r.link[jp] = 0
                        drop_last_loop(r, nl, &nsum)
                        loop_reac(r, jndx)
                        kndx = r.link[j] if iloop == 1 else 0
                        if kndx != 0:
                            loop_reac(r, kndx)
                    return

            # Helix morphing
            icase = 0
            if (iloop == 0 or nh > 2) and ip > 1 and jp < n:
                if iwc(r.iseq[ip - 1], r.iseq[jp + 1]) == 1:
                    icase = 1
                is_ = r.ibsp[ip - 1]
                js = r.ibsp[jp + 1]
                if is_ != 0 and r.link[is_] != 0:
                    icase = 0
                if js != 0 and r.link[jp + 1] != 0:
                    icase = 0
                if is_ == 0 and js == 0:
                    icase = 0
            if icase > 0:
                dg = deltag_hm(r, ip, jp) / 2.0
                atot = atot + arrhenius(dg, RATEM)
                if atot >= amax:
                    fire_morph(r, indx, i, j, k, ke, ip, jp, iloop, ns)
                    return

            # Defect diffusion. A reaction that reaches amax jumps to
            # the FORTRAN label 1 below (``jumped``).
            jumped = 0

            # Push
            icase = 0
            if r.link[ip] == 0:
                icase = 2
                if iloop == 1:
                    if nh == 2 and ns == 1:
                        icase = 3
                    if nh == 1 and ns == 3:
                        icase = 0
            elif iloop == 0 or k != ke:
                icase = 1
                if iloop == 1 and nh == 2 and ns == 1:
                    icase = 4
            if icase > 0:
                kp = ip - 1
                if (kp >= 1 and r.ibsp[kp] == 0
                        and iwc(r.iseq[kp], r.iseq[jp]) == 1):
                    dg = deltag_hd(r, ip, jp, kp) / 2.0
                    atot = atot + arrhenius(dg, RATED)
                    if atot >= amax:
                        jumped = 1
                if not jumped:
                    kp = jp + 1
                    if (kp <= n and r.ibsp[kp] == 0
                            and iwc(r.iseq[ip], r.iseq[kp]) == 1):
                        dg = deltag_hd(r, ip, jp, kp) / 2.0
                        atot = atot + arrhenius(dg, RATED)
                        if atot >= amax:
                            jumped = 1

            # Pull
            if not jumped:
                icase = 0
                if r.link[ip] != 0 and (iloop == 0 or k != ke):
                    ll = r.link[ip]
                    mh = r.nhlx[ll]
                    ms = r.nsgl[ll]
                    icase = 1
                    if mh == 1 and ms == 3:
                        icase = 0
                    if mh == 2 and ms == 1:
                        icase = 4
                if icase > 0:
                    kp = ip + 1
                    if (r.ibsp[kp] == 0
                            and iwc(r.iseq[kp], r.iseq[jp]) == 1):
                        dg = deltag_hd(r, ip, jp, kp) / 2.0
                        atot = atot + arrhenius(dg, RATED)
                        if atot >= amax:
                            jumped = 1
                    if not jumped:
                        kp = jp - 1
                        if (r.ibsp[kp] == 0
                                and iwc(r.iseq[ip], r.iseq[kp]) == 1):
                            dg = deltag_hd(r, ip, jp, kp) / 2.0
                            atot = atot + arrhenius(dg, RATED)

            # FORTRAN label 1
            if atot >= amax:
                fire_diffusion(r, indx, i, j, k, ke, ip, jp, kp, icase,
                               iloop, ns, nl, nsum)
                return

            # Open a base pair inside the closing helix
            if r.link[ip] == 0 and iloop == 1 and k == ke:
                is_ = ip + 1
                js = jp - 1
                while r.link[is_] == 0:
                    atot = atot + r.wrk1[is_]
                    is_ += 1
                    js -= 1
                    if atot >= amax:
                        nl = nl + 1
                        r.ibsp[is_ - 1] = 0
                        r.ibsp[js + 1] = 0
                        r.nl = nl
                        r.loops[nl] = js
                        r.link[js] = nl
                        r.link[is_ - 2] = nl
                        r.nhlx[nl] = 2
                        r.nsgl[nl] = 2
                        if nl > nsum:
                            r.nsum = 2 * nsum
                        jndx = r.link[js + 2]
                        reac_or_helx(r, jndx, js + 2)
                        jndx = r.link[js]
                        loop_reac(r, jndx)
                        kndx = r.link[is_]
                        if kndx != 0:
                            loop_reac(r, kndx)
                        return

            if k != ke:
                k = r.ibsp[k]
                icnt += 1

        k += 1
        icnt += 1


# =====================================================================
# Energy changes of helix moves (ENERGY/deltag_*.f90)
# =====================================================================

cdef double deltag_hi(Rna* r, int i, int j) noexcept nogil:
    """Opening pair (i, j) inside a helix (``DELTAG_HI``)."""
    cdef int* s = r.iseq
    cdef float ei = estack(s, i - 1, j + 1, i, j)
    cdef float es = estack(s, i, j, i + 1, j - 1)
    cdef float ef
    ei = ei + es
    ef = ebulge(s, i - 1, j + 1, i + 1, j - 1)
    return <double>ef - <double>ei


cdef inline void loop_of(Rna* r, int jj, int* i, int* j, int* nh,
                         int* ns, int* iloop) noexcept nogil:
    """Loop that the helix ending at ``jj`` sits in."""
    cdef int indx = r.link[jj]
    i[0] = r.loops[indx]
    j[0] = r.ibsp[i[0]]
    nh[0] = r.nhlx[indx]
    ns[0] = r.nsgl[indx]
    iloop[0] = 1
    if i[0] > j[0]:
        iloop[0] = 0
        i[0] = 1
        j[0] = r.n


cdef double deltag_he(Rna* r, int ii, int jj) noexcept nogil:
    """Extending helix (ii, jj) by (ii-1, jj+1) (``DELTAG_HE``)."""
    cdef int* s = r.iseq
    cdef int* b = r.ibsp
    cdef int n = r.n
    cdef int i, j, nh, ns, iloop, mh, ms, ip, jp, is_, js
    cdef float c = c_log()
    cdef float ei, ef, e1, e3, e5, e

    loop_of(r, jj, &i, &j, &nh, &ns, &iloop)

    # Final loop size
    mh = nh
    ms = ns - 2

    # Initial energy
    if nh == 1 and iloop == 1:
        ei = ehair(s, i, j)
    elif nh == 2 and iloop == 1:
        ip = i + 1
        while b[ip] == 0:
            ip += 1
        jp = b[ip]
        ei = ebulge(s, i, j, ip, jp)
    else:
        e = 0.0
        e5 = 0.0
        e3 = 0.0
        is_ = s[ii]
        js = s[jj]
        if iloop == 1:
            e = multiloop(ns, nh, c)
        if ii > 1 and b[ii - 1] == 0:
            e5 = edangle(s, ii, jj, ii - 1, n)
            if ii > 2:
                ip = ii - 2
                jp = b[ip]
                if jp != 0:
                    e5 = fmin32(e5, edangle(s, ip, jp, ii - 1, n))
            if ii > 3 and b[ii - 2] == 0:
                ip = ii - 3
                jp = b[ip]
                if jp != 0:
                    e = e + edangle(s, ip, jp, ii - 2, n)
        if jj < n and b[jj + 1] == 0:
            e3 = edangle(s, ii, jj, jj + 1, n)
            if jj < n - 1:
                ip = jj + 2
                jp = b[ip]
                if jp != 0:
                    e3 = fmin32(e3, edangle(s, ip, jp, jj + 1, n))
            if jj < n - 2 and b[jj + 2] == 0:
                ip = jj + 3
                jp = b[ip]
                if jp != 0:
                    e = e + edangle(s, ip, jp, jj + 2, n)
        ei = e + e3 + e5 + eaup(is_, js)

    # Final energy
    ef = estack(s, ii - 1, jj + 1, ii, jj)
    if mh == 1 and iloop == 1:
        e1 = ehair(s, i + 1, j - 1)
    elif mh == 2 and iloop == 1:
        if ms == 0:
            e1 = estack(s, ii - 2, jj + 2, ii - 1, jj + 1)
        else:
            ip = i + 1
            while b[ip] == 0:
                ip += 1
            jp = b[ip]
            if j == ii:
                e1 = ebulge(s, i + 1, j - 1, ip, jp)
            else:
                e1 = ebulge(s, i, j, ip - 1, jp + 1)
    else:
        e = 0.0
        e5 = 0.0
        e3 = 0.0
        is_ = s[ii - 1]
        js = s[jj + 1]
        if iloop == 1:
            e = multiloop(ms, mh, c)
        if ii > 2 and b[ii - 2] == 0:
            e5 = edangle(s, ii - 1, jj + 1, ii - 2, n)
            if ii > 3:
                ip = ii - 3
                jp = b[ip]
                if jp != 0:
                    e5 = fmin32(e5, edangle(s, ip, jp, ii - 2, n))
        if jj < n - 1 and b[jj + 2] == 0:
            e3 = edangle(s, ii - 1, jj + 1, jj + 2, n)
            if jj < n - 2:
                ip = jj + 3
                jp = b[ip]
                if jp != 0:
                    e3 = fmin32(e3, edangle(s, ip, jp, jj + 2, n))
        e1 = e + e3 + e5 + eaup(is_, js)
    ef = ef + e1
    return <double>ef - <double>ei


cdef double deltag_hr(Rna* r, int ii, int jj) noexcept nogil:
    """Retracting the end pair (ii, jj) of a helix (``DELTAG_HR``)."""
    cdef int* s = r.iseq
    cdef int* b = r.ibsp
    cdef int n = r.n
    cdef int i, j, nh, ns, iloop, mh, ms, lh, ls, k, ip, jp, is_, js
    cdef float c = c_log()
    cdef float e1, e2, e3, e4, e5, ed, ei, ef, e

    loop_of(r, jj, &i, &j, &nh, &ns, &iloop)
    if b[ii + 1] != jj - 1:
        k = r.link[ii]
        mh = r.nhlx[k]
        ms = r.nsgl[k]
    else:
        mh = 2
        ms = 0

    # Final loop size
    lh = nh + mh - 2
    ls = ns + ms + 2
    e4 = 0.0

    # Initial energy: the loop below the pair
    if nh == 1 and iloop == 1:
        e1 = ehair(s, i, j)
    elif nh == 2 and iloop == 1:
        ip = i + 1
        while b[ip] == 0:
            ip += 1
        jp = b[ip]
        e1 = ebulge(s, i, j, ip, jp)
        if mh > 2:
            is_ = s[i]
            js = s[j]
            if b[i + 1] == 0:
                e4 = e4 + edangle(s, i, j, i + 1, n)
            if b[j - 1] == 0:
                e4 = e4 + edangle(s, i, j, j - 1, n)
            e4 = e4 + eaup(is_, js)
    else:
        e1 = 0.0
        e5 = 0.0
        e3 = 0.0
        is_ = s[ii]
        js = s[jj]
        if iloop == 1:
            e1 = multiloop(ns, nh, c)
        if ii > 1 and b[ii - 1] == 0:
            e5 = edangle(s, ii, jj, ii - 1, n)
            if ii > 2:
                ip = ii - 2
                jp = b[ip]
                if jp != 0:
                    ed = edangle(s, ip, jp, ii - 1, n)
                    e5 = fmin32(e5, ed)
                    e4 = e4 + ed
        if jj < n and b[jj + 1] == 0:
            e3 = edangle(s, ii, jj, jj + 1, n)
            if jj < n - 1:
                ip = jj + 2
                jp = b[ip]
                if jp != 0:
                    ed = edangle(s, ip, jp, jj + 1, n)
                    e3 = fmin32(e3, ed)
                    e4 = e4 + ed
        e1 = e1 + e3 + e5 + eaup(is_, js)

    # Initial energy: the loop above the pair
    if mh == 1:
        e2 = ehair(s, ii, jj)
    elif mh == 2:
        if ms == 0:
            e2 = estack(s, ii, jj, ii + 1, jj - 1)
        else:
            ip = ii + 1
            while b[ip] == 0:
                ip += 1
            jp = b[ip]
            e2 = ebulge(s, ii, jj, ip, jp)
            if nh > 2 or iloop == 0:
                is_ = s[ip]
                js = s[jp]
                if b[ip - 1] == 0:
                    e4 = e4 + edangle(s, ip, jp, ip - 1, n)
                if b[jp + 1] == 0:
                    e4 = e4 + edangle(s, ip, jp, jp + 1, n)
                e4 = e4 + eaup(is_, js)
    else:
        e = multiloop(ms, mh, c)
        e5 = 0.0
        e3 = 0.0
        is_ = s[ii]
        js = s[jj]
        if b[jj - 1] == 0:
            e5 = edangle(s, ii, jj, jj - 1, n)
            ip = jj - 2
            jp = b[ip]
            if jp != 0:
                ed = edangle(s, ip, jp, jj - 1, n)
                e5 = fmin32(e5, ed)
                e4 = e4 + ed
        if b[ii + 1] == 0:
            e3 = edangle(s, ii, jj, ii + 1, n)
            ip = ii + 2
            jp = b[ip]
            if jp != 0:
                ed = edangle(s, ip, jp, ii + 1, n)
                e3 = fmin32(e3, ed)
                e4 = e4 + ed
        e2 = e + e3 + e5 + eaup(is_, js)

    ei = e1 + e2

    # Final energy: the merged loop
    if lh == 1 and iloop == 1:
        if j == ii:
            ef = ehair(s, i - 1, j + 1)
        else:
            ef = ehair(s, i, j)
    elif lh == 2 and iloop == 1:
        ip = ii + 1
        if mh == 1:
            ip = i + 1
        if j == ii:
            ip = i + 1
        while b[ip] == 0:
            ip += 1
        jp = b[ip]
        if nh > 2:
            e3 = 0.0
            e5 = 0.0
            if ip == ii:
                ip = jj + 1
                while b[ip] == 0:
                    ip += 1
                jp = b[ip]
            is_ = s[i]
            js = s[j]
            if i + 2 != ii and b[i + 1] == 0:
                e3 = edangle(s, i, j, i + 1, n)
            if j - 2 != jj and b[j - 1] == 0:
                e5 = edangle(s, i, j, j - 1, n)
            e1 = e1 + eaup(is_, js)
            is_ = s[ip]
            js = s[jp]
            if ip - 2 != jj and b[ip - 1] == 0:
                ed = edangle(s, ip, jp, ip - 1, n)
                if ip - 2 == i:
                    e3 = fmin32(e3, ed)
                else:
                    e3 = e3 + ed
            if jp + 2 != ii and b[jp + 1] == 0:
                ed = edangle(s, ip, jp, jp + 1, n)
                if jp + 2 == j:
                    e5 = fmin32(e5, ed)
                else:
                    e5 = e5 + ed
            e1 = e1 + eaup(is_, js)
            e1 = e1 + e3 + e5
            ei = e1 + e2
        if j == ii:
            ef = ebulge(s, i - 1, j + 1, ip, jp)
        else:
            ef = ebulge(s, i, j, ip, jp)
    else:
        e = 0.0
        e5 = 0.0
        e3 = 0.0
        if iloop == 1:
            e = multiloop(ls, lh, c)
        ip = ii + 1
        jp = b[ip]
        if jp != 0:
            e5 = edangle(s, ip, jp, ii, n)
        if ii > 1:
            ip = ii - 1
            jp = b[ip]
            if jp != 0:
                e5 = fmin32(e5, edangle(s, ip, jp, ii, n))
        ip = jj - 1
        jp = b[ip]
        if jp != 0:
            e3 = edangle(s, ip, jp, jj, n)
        if jj < n:
            ip = jj + 1
            jp = b[ip]
            if jp != 0:
                e3 = fmin32(e3, edangle(s, ip, jp, jj, n))
        if mh == 2 and ms == 0:
            e = e + eaup(s[ii + 1], s[jj - 1])
        ef = e + e3 + e4 + e5
    return <double>ef - <double>ei


cdef double deltag_hm(Rna* r, int ii, int jj) noexcept nogil:
    """Helix (ii, jj) morphing onto (ii-1, jj+1) (``DELTAG_HM``)."""
    cdef int* s = r.iseq
    cdef int* b = r.ibsp
    cdef int n = r.n
    cdef int i, j, nh, ns, iloop, mh, ms, ip, jp, kp, lp, is_, js
    cdef float c = c_log()
    cdef float e1, e2, e3, e4, e5, ed, ei, ef, e

    loop_of(r, jj, &i, &j, &nh, &ns, &iloop)

    # Final loop size
    mh = nh
    ms = ns
    if b[ii - 1] != 0 and b[jj + 1] != 0:
        ms = ms + 2
    e4 = 0.0

    # Initial energy
    ei = 0.0
    if iloop == 1:
        ei = multiloop(ns, nh, c)
    ei = ei + eaup(s[ii], s[jj])

    # 5' side
    if b[ii - 1] != 0:
        jp = ii - 1
        ip = b[jp]
        is_ = s[ip]
        js = s[jp]
        e = estack(s, ip, jp, ip + 1, jp - 1)
        e5 = 0.0
        if ip > 1 and b[ip - 1] == 0:
            e5 = edangle(s, ip, jp, ip - 1, n)
            if ip > 2:
                kp = ip - 2
                lp = b[kp]
                if lp != 0:
                    ed = edangle(s, kp, lp, ip - 1, n)
                    if lp != jj + 1:
                        e4 = e4 + ed
                    e5 = fmin32(e5, ed)
        e1 = e + e5 + eaup(is_, js)
        is_ = s[ip + 1]
        js = s[jp - 1]
        e5 = edangle(s, ip + 1, jp - 1, ip, n)
        if ip > 1 and b[ip - 1] != 0:
            kp = ip - 1
            lp = b[kp]
            if lp != jj + 1:
                e5 = fmin32(e5, edangle(s, kp, lp, ip, n))
        e4 = e4 + e5 + eaup(is_, js)
    else:
        e5 = edangle(s, ii, jj, ii - 1, n)
        if ii > 2:
            ip = ii - 2
            jp = b[ip]
            if jp != 0:
                e5 = fmin32(e5, edangle(s, ip, jp, ii - 1, n))
            elif ii > 3:
                kp = ii - 3
                lp = b[kp]
                if lp != 0:
                    e5 = e5 + edangle(s, kp, lp, ii - 2, n)
        e1 = e5

    # 3' side
    if b[jj + 1] != 0:
        ip = jj + 1
        jp = b[ip]
        is_ = s[ip]
        js = s[jp]
        e = estack(s, ip, jp, ip + 1, jp - 1)
        e3 = 0.0
        if jp < n and b[jp + 1] == 0:
            e3 = edangle(s, ip, jp, jp + 1, n)
            if jp < n - 1:
                kp = jp + 2
                lp = b[kp]
                if lp != 0:
                    ed = edangle(s, kp, lp, jp + 1, n)
                    if lp != ii - 1:
                        e4 = e4 + ed
                        e3 = fmin32(e3, ed)
                    else:
                        e3 = 0.0
        e2 = e + e3 + eaup(is_, js)
        is_ = s[ip + 1]
        js = s[jp - 1]
        e3 = edangle(s, ip + 1, jp - 1, jp, n)
        if jp < n and b[jp + 1] != 0:
            kp = jp + 1
            lp = b[kp]
            if lp != ii - 1:
                e3 = fmin32(e3, edangle(s, kp, lp, jp, n))
        e4 = e4 + e3 + eaup(is_, js)
    else:
        e3 = edangle(s, ii, jj, jj + 1, n)
        if jj < n - 1:
            ip = jj + 2
            jp = b[ip]
            if jp != 0:
                e3 = fmin32(e3, edangle(s, ip, jp, jj + 1, n))
            elif jj < n - 2:
                kp = jj + 3
                lp = b[kp]
                if lp != 0:
                    e3 = e3 + edangle(s, kp, lp, jj + 2, n)
        e2 = e3

    ei = ei + e1 + e2

    # Final energy
    ef = 0.0
    e5 = 0.0
    e3 = 0.0
    ip = ii - 1
    jp = jj + 1
    is_ = s[ip]
    js = s[jp]
    if iloop == 1:
        ef = multiloop(ms, mh, c)
    ed = estack(s, ip, jp, ii, jj)
    ef = ef + ed + eaup(is_, js)
    if ip > 1 and b[ip - 1] == 0:
        e5 = edangle(s, ip, jp, ip - 1, n)
        if ip > 2:
            kp = ip - 2
            lp = b[kp]
            if lp != 0:
                e5 = fmin32(e5, edangle(s, kp, lp, ip - 1, n))
    if jp < n and b[jp + 1] == 0:
        e3 = edangle(s, ip, jp, jp + 1, n)
        if jp < n - 1:
            kp = jp + 2
            lp = b[kp]
            if lp != 0:
                e3 = fmin32(e3, edangle(s, kp, lp, jp + 1, n))
    ef = ef + e5 + e3 + e4
    return <double>ef - <double>ei


cdef double deltag_hd(Rna* r, int ii, int jj, int kk) noexcept nogil:
    """Defect diffusion: pair (ii, jj) moves onto nucleotide ``kk``
    (``DELTAG_HD``)."""
    cdef int* s = r.iseq
    cdef int* b = r.ibsp
    cdef int n = r.n
    cdef int i, j, nh, ns, iloop, mh, ms, k, ll, ip, jp, is_, js
    cdef int kloop = 1
    cdef int shift
    cdef float c = c_log()
    cdef float e1, e2, e3, e4, e5, ed, ei, ef

    loop_of(r, jj, &i, &j, &nh, &ns, &iloop)
    if r.link[ii] != 0:
        k = r.link[ii]
        mh = r.nhlx[k]
        ms = r.nsgl[k]
        k = r.loops[k]
        ll = b[k]
        if k > ll:
            kloop = 0
    else:
        mh = 2
        ms = 0

    e4 = 0.0

    # Initial energy: loop below
    e1 = 0.0
    if nh == 1 and iloop == 1:
        e1 = ehair(s, i, j)
    elif nh == 2 and iloop == 1:
        ip = i + 1
        while b[ip] == 0:
            ip += 1
        jp = b[ip]
        e1 = ebulge(s, i, j, ip, jp)
    else:
        e5 = 0.0
        e3 = 0.0
        is_ = s[ii]
        js = s[jj]
        if iloop == 1:
            e1 = multiloop(ns, nh, c)
        if ii > 1 and b[ii - 1] == 0:
            e5 = edangle(s, ii, jj, ii - 1, n)
            if ii > 2:
                ip = ii - 2
                jp = b[ip]
                if jp != 0:
                    ed = edangle(s, ip, jp, ii - 1, n)
                    if kk == ii + 1:
                        e4 = e4 + ed
                    e5 = fmin32(e5, ed)
            if ii > 3 and kk == ii - 1 and b[ii - 2] == 0:
                ip = ii - 3
                jp = b[ip]
                if jp != 0:
                    e1 = e1 + edangle(s, ip, jp, ii - 2, n)
        if jj < n and b[jj + 1] == 0:
            e3 = edangle(s, ii, jj, jj + 1, n)
            if jj < n - 1:
                ip = jj + 2
                jp = b[ip]
                if jp != 0:
                    ed = edangle(s, ip, jp, jj + 1, n)
                    if kk == jj - 1:
                        e4 = e4 + ed
                    e3 = fmin32(e3, ed)
            if jj < n - 2 and kk == jj + 1 and b[jj + 2] == 0:
                ip = jj + 3
                jp = b[ip]
                if jp != 0:
                    e1 = e1 + edangle(s, ip, jp, jj + 2, n)
        e1 = e1 + e3 + e5 + eaup(is_, js)

    # Initial energy: loop above
    e2 = 0.0
    if mh == 1 and kloop == 1:
        e2 = ehair(s, ii, jj)
    elif mh == 2 and kloop == 1:
        if ms == 0:
            e2 = estack(s, ii, jj, ii + 1, jj - 1)
        else:
            ip = ii + 1
            while b[ip] == 0:
                ip += 1
            jp = b[ip]
            e2 = ebulge(s, ii, jj, ip, jp)
    else:
        e5 = 0.0
        e3 = 0.0
        is_ = s[ii]
        js = s[jj]
        if kloop == 1:
            e2 = multiloop(ms, mh, c)
        if jj > 1 and b[jj - 1] == 0:
            e5 = edangle(s, ii, jj, jj - 1, n)
            if jj > 2:
                ip = jj - 2
                jp = b[ip]
                if jp != 0:
                    ed = edangle(s, ip, jp, jj - 1, n)
                    if kk == jj + 1:
                        e4 = e4 + ed
                    e5 = fmin32(e5, ed)
            if jj > 3 and kk == jj - 1 and b[jj - 2] == 0:
                ip = jj - 3
                jp = b[ip]
                if jp != 0:
                    e2 = e2 + edangle(s, ip, jp, jj - 2, n)
        if ii < n and b[ii + 1] == 0:
            e3 = edangle(s, ii, jj, ii + 1, n)
            if ii < n - 1:
                ip = ii + 2
                jp = b[ip]
                if jp != 0:
                    ed = edangle(s, ip, jp, ii + 1, n)
                    if kk == ii - 1:
                        e4 = e4 + ed
                    e3 = fmin32(e3, ed)
            if ii < n - 2 and kk == ii + 1 and b[ii + 2] == 0:
                ip = ii + 3
                jp = b[ip]
                if jp != 0:
                    e2 = e2 + edangle(s, ip, jp, ii + 2, n)
        e2 = e2 + e3 + e5 + eaup(is_, js)

    ei = e1 + e2

    # Final energy: loop sizes after the move
    if kk == ii - 1 or kk == jj + 1:
        ns = ns - 1
        ms = ms + 1
    else:
        ns = ns + 1
        ms = ms - 1

    # Final energy: loop below
    if nh == 1 and iloop == 1:
        if kk == i - 1 or kk == i + 1:
            e1 = ehair(s, kk, j)
        if kk == j - 1 or kk == j + 1:
            e1 = ehair(s, i, kk)
    elif nh == 2 and iloop == 1:
        if ns == 0:
            if kk == ii - 1:
                e1 = estack(s, kk - 1, jj + 1, kk, jj)
            else:
                e1 = estack(s, ii - 1, kk + 1, ii, kk)
        else:
            ip = i + 1
            while b[ip] == 0:
                ip += 1
            jp = b[ip]
            shift = kk == ii + 1 or kk == ii - 1
            if ii == j:
                if shift:
                    e1 = ebulge(s, jj, kk, ip, jp)
                else:
                    e1 = ebulge(s, kk, ii, ip, jp)
            elif shift:
                e1 = ebulge(s, i, j, kk, jj)
            else:
                e1 = ebulge(s, i, j, ii, kk)
    else:
        e1 = 0.0
        e5 = 0.0
        e3 = 0.0
        is_ = 0
        js = 0
        if iloop == 1:
            e1 = multiloop(ns, nh, c)
        if kk == jj + 1 or kk == jj - 1:
            is_ = s[ii]
            js = s[kk]
            if ii > 1 and b[ii - 1] == 0:
                e5 = edangle(s, ii, kk, ii - 1, n)
                if ii > 2:
                    ip = ii - 2
                    jp = b[ip]
                    if jp != 0:
                        e5 = fmin32(e5, edangle(s, ip, jp, ii - 1, n))
            if kk < n and (b[kk + 1] == 0 or kk == jj - 1):
                e3 = edangle(s, ii, kk, kk + 1, n)
                if kk < n - 1:
                    ip = kk + 2
                    jp = b[ip]
                    if jp != 0:
                        e3 = fmin32(e3, edangle(s, ip, jp, kk + 1, n))
        if kk == ii - 1 or kk == ii + 1:
            is_ = s[kk]
            js = s[jj]
            if kk > 1 and (b[kk - 1] == 0 or kk == ii + 1):
                e5 = edangle(s, kk, jj, kk - 1, n)
                if kk > 2:
                    ip = kk - 2
                    jp = b[ip]
                    if jp != 0:
                        e5 = fmin32(e5, edangle(s, ip, jp, kk - 1, n))
            if jj < n and b[jj + 1] == 0:
                e3 = edangle(s, kk, jj, jj + 1, n)
                if jj < n - 1:
                    ip = jj + 2
                    jp = b[ip]
                    if jp != 0:
                        e3 = fmin32(e3, edangle(s, ip, jp, jj + 1, n))
        e1 = e1 + e3 + e5 + eaup(is_, js)

    # Final energy: loop above
    if mh == 1 and kloop == 1:
        if kk == ii - 1 or kk == ii + 1:
            e2 = ehair(s, kk, jj)
        if kk == jj - 1 or kk == jj + 1:
            e2 = ehair(s, ii, kk)
    elif mh == 2 and kloop == 1:
        if ms == 0:
            if kk == ii + 1:
                e2 = estack(s, kk, jj, kk + 1, jj - 1)
            else:
                e2 = estack(s, ii, kk, ii + 1, kk - 1)
        else:
            ip = ii + 1
            while b[ip] == 0:
                ip += 1
            jp = b[ip]
            if kk == ii + 1 or kk == ii - 1:
                e2 = ebulge(s, kk, jj, ip, jp)
            else:
                e2 = ebulge(s, ii, kk, ip, jp)
    else:
        e2 = 0.0
        e5 = 0.0
        e3 = 0.0
        is_ = 0
        js = 0
        if kloop == 1:
            e2 = multiloop(ms, mh, c)
        if kk == jj + 1 or kk == jj - 1:
            is_ = s[ii]
            js = s[kk]
            if kk > 1 and (b[kk - 1] == 0 or kk == jj + 1):
                e5 = edangle(s, ii, kk, kk - 1, n)
                if kk > 2:
                    ip = kk - 2
                    jp = b[ip]
                    if jp != 0:
                        e5 = fmin32(e5, edangle(s, ip, jp, kk - 1, n))
            if ii < n and b[ii + 1] == 0:
                e3 = edangle(s, ii, kk, ii + 1, n)
                if ii < n - 1:
                    ip = ii + 2
                    jp = b[ip]
                    if jp != 0:
                        e3 = fmin32(e3, edangle(s, ip, jp, ii + 1, n))
        if kk == ii - 1 or kk == ii + 1:
            is_ = s[kk]
            js = s[jj]
            if jj > 1 and b[jj - 1] == 0:
                e5 = edangle(s, kk, jj, jj - 1, n)
                if jj > 2:
                    ip = jj - 2
                    jp = b[ip]
                    if jp != 0:
                        e5 = fmin32(e5, edangle(s, ip, jp, jj - 1, n))
            if kk < n and (b[kk + 1] == 0 or kk == ii - 1):
                e3 = edangle(s, kk, jj, kk + 1, n)
                if kk < n - 1:
                    ip = kk + 2
                    jp = b[ip]
                    if jp != 0:
                        e3 = fmin32(e3, edangle(s, ip, jp, kk + 1, n))
        e2 = e2 + e3 + e5 + eaup(is_, js)

    ef = e1 + e2 + e4
    return <double>ef - <double>ei


# =====================================================================
# Random numbers (RANDOM) and the SSA step (SSAREACTION)
# =====================================================================

cdef inline double lcg_next(int* seed) noexcept nogil:
    """Park-Miller generator with Schrage's method (``RANDOM``)."""
    cdef int q = 127773
    cdef int hi = seed[0] / q
    cdef int lo = seed[0] % q
    cdef long long wide
    cdef int test
    if lo < 0:
        lo = lo + q
    # 32-bit wrap-around arithmetic, as the FORTRAN INTEGER code
    wide = <long long>16807 * lo - <long long>2836 * hi
    test = <int>(<unsigned int>wide)
    if test > 0:
        seed[0] = test
    else:
        seed[0] = <int>(<unsigned int>test + <unsigned int>2147483647)
    return <double>seed[0] / <double>2147483647


cdef inline double ssa_wait(Rna* r, int* seed,
                            double* time) noexcept nogil:
    """First half of ``SSAREACTION``: advance time by the waiting time
    and return the total rate."""
    cdef double atot = r.psum[r.nsum / 2]
    cdef double rnd = lcg_next(seed)
    cdef double tau = log(1.0 / rnd)
    tau = tau / atot
    time[0] = time[0] + tau
    return atot


cdef inline void ssa_fire(Rna* r, int* seed, double atot) noexcept nogil:
    """Second half of ``SSAREACTION``: select and fire a reaction."""
    cdef int n = r.nsum / 2
    cdef int i, j, indx
    cdef double rnd = lcg_next(seed)
    cdef double amax = rnd * atot
    i = n
    while n % 2 == 0:
        n = n / 2
        j = i - n
        rnd = r.psum[j]
        if rnd >= amax:
            i = j
        else:
            i = i + n
            amax = amax - rnd
    rnd = r.ptot[i]
    if rnd >= amax:
        indx = i
    else:
        indx = i + 1
        amax = amax - rnd
    loop_fire(r, indx, amax)


# =====================================================================
# Python-facing objects
# =====================================================================

cdef int* encode_sequence(str sequence, int extra) except NULL:
    """``CONVERT``: A=1, C=2, G=3, U/T=4, other letters 0."""
    cdef int n = len(sequence)
    cdef int* s = <int*>calloc(n + extra + 1, sizeof(int))
    cdef int k
    cdef str ch
    if s == NULL:
        raise MemoryError()
    for k in range(n):
        ch = sequence[k]
        if ch == "A" or ch == "a":
            s[k + 1] = 1
        elif ch == "C" or ch == "c":
            s[k + 1] = 2
        elif ch == "G" or ch == "g":
            s[k + 1] = 3
        elif ch in ("U", "u", "T", "t"):
            s[k + 1] = 4
    return s


cdef str pairs_to_dot_bracket(int* b, int n):
    """``V2CT 'V'``: pair table to dot-bracket."""
    cdef bytearray out = bytearray(b"." * n)
    cdef int i, j
    for i in range(1, n + 1):
        j = b[i]
        if j > i:
            out[i - 1] = 40  # "("
            out[j - 1] = 41  # ")"
    return out.decode("ascii")


cdef void copy_pairs(object pairs, int* b, int n) except *:
    """Copy a 1-based pair table (index 0 unused) into ``b``."""
    cdef int i
    if len(pairs) < n + 1:
        raise ValueError("pair table must have n + 1 entries")
    for i in range(1, n + 1):
        b[i] = pairs[i]


def structure_energy(str sequence, object pairs):
    """Free energy (kcal/mol) of a structure (``ESTRUC``).

    Parameters
    ----------
    sequence
        Nucleotides A, C, G, U/T.
    pairs
        1-based pair table of length ``n + 1``; ``pairs[i]`` is the
        partner of ``i`` or 0. Index 0 is ignored.

    Returns
    -------
    float
        The single precision KFOLD energy, as a Python float.
    """
    cdef int n = len(sequence)
    cdef int* s = encode_sequence(sequence, PAD)
    cdef int* b = <int*>calloc(n + PAD + 1, sizeof(int))
    cdef float e
    try:
        copy_pairs(pairs, b, n)
        e = estruc(s, b, n)
    finally:
        free(s)
        free(b)
    return e


def nucleation_table(int n):
    """Nucleation rates (1/us) by loop size ``i = 0..n`` (``SETUPNUC``).

    Entry 0 is unused; entries 1 to 4 are zero.
    """
    cdef double* p = <double*>calloc(n + 1, sizeof(double))
    if p == NULL:
        raise MemoryError()
    setupnuc(p, n)
    out = [p[i] for i in range(n + 1)]
    free(p)
    return out


def random_stream(int seed, int count):
    """Draw ``count`` values from KFOLD's generator (``RANDOM``).

    Returns
    -------
    list of tuple
        ``(seed_after_draw, value)`` for every draw.
    """
    cdef int state = seed
    out = []
    for _ in range(count):
        value = lcg_next(&state)
        out.append((state, value))
    return out


cdef class Engine:
    """Low-level KFOLD simulation state (``RNA_STRUC`` plus seed/time).

    Prefer :class:`cykfold.KFold`, which validates inputs. ``start``
    and ``stop`` pair tables are 1-based lists of length ``n + 1``.
    """

    cdef Rna r
    cdef int seed
    cdef double time_
    cdef long long steps_
    cdef int* start
    cdef readonly str sequence

    def __cinit__(self, str sequence, object start=None,
                  int seed=61928712):
        cdef int n = len(sequence)
        cdef size_t per_nt = n + PAD + 1
        cdef size_t per_loop = 2 * n + 17
        if n == 0:
            raise ValueError("empty sequence")
        self.sequence = sequence
        self.r.n = n
        self.r.iseq = encode_sequence(sequence, PAD)
        self.r.ibsp = <int*>calloc(per_nt, sizeof(int))
        self.r.link = <int*>calloc(per_nt, sizeof(int))
        self.r.loops = <int*>calloc(per_nt, sizeof(int))
        self.r.nhlx = <int*>calloc(per_nt, sizeof(int))
        self.r.nsgl = <int*>calloc(per_nt, sizeof(int))
        self.r.psum = <double*>calloc(per_loop, sizeof(double))
        self.r.ptot = <double*>calloc(per_loop, sizeof(double))
        self.r.wrk1 = <double*>calloc(per_nt, sizeof(double))
        self.r.wrk2 = <double*>calloc(per_nt, sizeof(double))
        self.r.pnuc = <double*>calloc(n + 1, sizeof(double))
        self.start = <int*>calloc(per_nt, sizeof(int))
        if (self.r.ibsp == NULL or self.r.link == NULL
                or self.r.loops == NULL or self.r.nhlx == NULL
                or self.r.nsgl == NULL or self.r.psum == NULL
                or self.r.ptot == NULL or self.r.wrk1 == NULL
                or self.r.wrk2 == NULL or self.r.pnuc == NULL
                or self.start == NULL):
            raise MemoryError()
        if start is not None:
            copy_pairs(start, self.start, n)
        setupnuc(self.r.pnuc, n)
        self.seed = seed
        self.restart()

    def __dealloc__(self):
        free(self.r.iseq)
        free(self.r.ibsp)
        free(self.r.link)
        free(self.r.loops)
        free(self.r.nhlx)
        free(self.r.nsgl)
        free(self.r.psum)
        free(self.r.ptot)
        free(self.r.wrk1)
        free(self.r.wrk2)
        free(self.r.pnuc)
        free(self.start)

    def restart(self):
        """Back to the start structure at time 0 (seed continues)."""
        cdef int i
        for i in range(self.r.n + PAD + 1):
            self.r.ibsp[i] = self.start[i]
        loop_init(&self.r)
        self.time_ = 0.0
        self.steps_ = 0

    def step(self):
        """Fire one reaction and return the new time (us)."""
        cdef double atot
        with nogil:
            atot = ssa_wait(&self.r, &self.seed, &self.time_)
            ssa_fire(&self.r, &self.seed, atot)
        self.steps_ += 1
        return self.time_

    def run(self, double tmax, object stop=None):
        """Restart and run KFOLD's main loop until ``tmax`` (us) or the
        ``stop`` pair table is reached.

        Returns
        -------
        tuple
            ``(times, energies, structures, first_passage, end_time,
            steps)``. Snapshots follow KFOLD's output schedule;
            ``first_passage`` is None if the stop was not reached.
        """
        cdef int n = self.r.n
        cdef int* target = NULL
        cdef int io = 1
        cdef double dt = 1.0e-2
        cdef double tout = dt
        cdef double time = 0.0
        cdef double atot
        cdef int i, same, use_stop = 0
        times = []
        energies = []
        structures = []
        first_passage = None

        if stop is not None:
            target = <int*>calloc(n + PAD + 1, sizeof(int))
            if target == NULL:
                raise MemoryError()
            copy_pairs(stop, target, n)
            use_stop = 1
        self.restart()
        try:
            while time < tmax:
                atot = ssa_wait(&self.r, &self.seed, &time)

                # Output the structure present at tout
                if time > tout:
                    times.append(tout)
                    energies.append(
                        estruc(self.r.iseq, self.r.ibsp, n))
                    structures.append(
                        pairs_to_dot_bracket(self.r.ibsp, n))
                ssa_fire(&self.r, &self.seed, atot)
                self.steps_ += 1

                # Advance the log-spaced output time
                if time > tout:
                    tout = tout + dt
                    io += 1
                    if io > 9:
                        io = 1
                        dt = dt * 10.0

                # Stop structure reached?
                if use_stop:
                    same = 1
                    for i in range(1, n + 1):
                        if target[i] != self.r.ibsp[i]:
                            same = 0
                            break
                    if same:
                        first_passage = time
                        break
        finally:
            free(target)
        self.time_ = time
        return (times, energies, structures, first_passage, time,
                self.steps_)

    @property
    def n(self):
        """Number of nucleotides."""
        return self.r.n

    @property
    def time(self):
        """Current time (us)."""
        return self.time_

    @property
    def steps(self):
        """Reactions fired since the last restart."""
        return self.steps_

    @property
    def rng_seed(self):
        """Current internal state of the random number generator."""
        return self.seed

    @property
    def total_rate(self):
        """Total rate (1/us) of leaving the current structure."""
        return self.r.psum[self.r.nsum / 2]

    @property
    def energy(self):
        """Free energy (kcal/mol) of the current structure."""
        return estruc(self.r.iseq, self.r.ibsp, self.r.n)

    @property
    def structure(self):
        """Current structure in dot-bracket notation."""
        return pairs_to_dot_bracket(self.r.ibsp, self.r.n)

    @property
    def pairs(self):
        """Current 1-based pair table (index 0 unused)."""
        return [self.r.ibsp[i] for i in range(self.r.n + 1)]

    def loops(self):
        """Current loops as ``(closing nucleotide, helices, unpaired)``
        in internal order; loop 1 is the exterior loop."""
        return [
            (self.r.loops[ll], self.r.nhlx[ll], self.r.nsgl[ll])
            for ll in range(1, self.r.nl + 1)
        ]
