import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_k] = "1"
import itertools
import math
import sys
import time
from fractions import Fraction as Fr
import numpy as np

if os.name == "nt":
    try:
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    except Exception:
        pass

T0, FAILS, COUNT = time.time(), [], 0


def check(name, ok, info=""):
    global COUNT
    COUNT += 1
    if not ok:
        FAILS.append(name)
    print(("PASS " if ok else "FAIL ") + name + ("   [" + info + "]" if info else ""), flush=True)


def head(s):
    print("\n-- %s   (%.0f s)" % (s, time.time() - T0), flush=True)


def rnd(x, d=4):
    return "%.*f" % (d, Fr(math.floor(x * 10**d + Fr(1, 2)), 10**d))


def down(x, d=4):
    return "%.*f" % (d, math.floor(x * 10**d) / 10**d)


def up_(x, d=4):
    return "%.*f" % (d, math.ceil(x * 10**d) / 10**d)


SHAPES = [(0,), (0, 1), (0, 2), (0, 1, 2)]
S1209 = (Fr(math.isqrt(1209 * 10**60), 10**30), Fr(math.isqrt(1209 * 10**60) + 1, 10**30))
LAM = tuple((131 + 3 * s) / 1250 for s in S1209)
THETA = Fr(8829, 78125)
P1 = [Fr(2, 5), Fr(1, 25), Fr(0), Fr(0)]
P2 = [Fr(3, 5), Fr(8, 25), Fr(1, 25), Fr(1, 25)]
V1 = [Fr(2, 5), Fr(3, 5), Fr(0), Fr(0)]
V2 = [Fr(0), Fr(1, 25), Fr(2, 25), Fr(6, 25)]
M = [[P1[i] * V1[j] + P2[i] * V2[j] for j in range(4)] for i in range(4)]
RV = [Fr(1015), Fr(108), Fr(1), Fr(1)]
TEX, CLAIMS = {}, []


def mv(A, x):
    return [sum(a * b for a, b in zip(row, x)) for row in A]


def dot(x, y):
    return sum(a * b for a, b in zip(x, y))


def pop(n):
    c = np.zeros(1, dtype=np.int64)
    for _ in range(n):
        c = np.concatenate([c, c + 1])
    return c


PC = {n: pop(n) for n in (1, 2, 4, 8, 16)}


def order(n):
    if n == 2:
        return [], [(0, 1)]
    B = [(n - 1, 0)] + [(j, j + 1) for j in range(n - 3, 0, -2)]
    A = [(j, j + 1) for j in range(n - 2, -1, -2)]
    return B, A


def fwd(p, n, e, w):
    idx = np.arange(2**n)
    a, b = 1 << e[0], 1 << e[1]
    base = idx & ~(a | b)
    act = idx != base
    q = np.where(act, 0, 5 * p)
    m = np.zeros(2**n, dtype=np.int64)
    np.add.at(m, base[act], p[act])
    m = m[base]
    q = q + np.where(idx == base | a, m, 0) + np.where(idx == base | b, m, 0) + np.where(idx == base | a | b, 3 * m, 0)
    if w is not None:
        q[PC[n] > w] = 0
    return q


def adj(g, n, e, w):
    idx = np.arange(2**n)
    a, b = 1 << e[0], 1 << e[1]
    base = idx & ~(a | b)
    if w is not None:
        g = np.where(PC[n] > w, 0, g)
    return np.where(idx == base, 5 * g, g[base | a] + g[base | b] + 3 * g[base | a | b])


def lift(p, m):
    q = np.zeros(4**m, dtype=np.int64)
    idx = np.arange(2**m)
    f = np.zeros(2**m, dtype=np.int64)
    for j in range(m):
        f |= ((idx >> j) & 1) << (2 * j)
    q[f] = p
    return q


_law = {}


def law(n, w=None):
    if (n, w) in _law:
        return _law[n, w]
    if n == 1:
        return np.array([0, 1], dtype=np.int64), 1
    p, den = law(n // 2, w)
    p = lift(p, n // 2)
    for part in order(n):
        for e in part:
            p, den = fwd(p, n, e, w), den * 5
    _law[n, w] = (p, den)
    return p, den


def brute(N, w=None):
    m = N // 2
    p, den = law(m, w)
    p = lift(p, m)
    B, A = order(N)
    for e in B:
        p, den = fwd(p, N, e, w), den * 5
    nz = np.nonzero(p)[0]
    pn = [int(v) for v in p[nz]]
    out = []
    for k in range(1, N + 1):
        g = (PC[N] == k).astype(np.int64)
        for e in reversed(A):
            g = adj(g, N, e, w)
        out.append(Fr(sum(a * int(b) for a, b in zip(pn, g[nz])), den * 5**len(A) * 3**k))
    return out


def mu_of(r):
    return (2 * r + 3 * r * r) / 5


def runs_a(mu, n):
    g = mu * (1 - mu) / 25
    a = [Fr(1), (2 * mu + 3 * mu * mu) / 5]
    while len(a) <= n:
        a.append(mu * a[-1] + g * a[-2])
    return a


def ring_c(mu, m):
    g = mu * (1 - mu) / 25
    c = [Fr(2), mu]
    while len(c) <= m:
        c.append(mu * c[-1] + g * c[-2])
    return c[m]


def poly_brute(l, ring):
    c = {}
    for ch in itertools.product((0, 1, 2), repeat=l):
        D, wt = set(), 1
        for j, x in enumerate(ch):
            i = (j - 1) % l if ring else j - 1
            if x != 1:
                D.add(i)
            if x != 0:
                D.add(j)
            wt *= 3 if x == 2 else 1
        c[len(D)] = c.get(len(D), 0) + wt
    return {k: Fr(v, 5**l) for k, v in c.items()}


head("Lemma S2 (run lengths and the full ring)")
ok = True
for mu in (Fr(1, 5), Fr(3, 7), Fr(8, 15)):
    a = runs_a(mu, 8)
    ok &= all(sum(v * mu**k for k, v in poly_brute(l, False).items()) == a[l] for l in range(1, 9))
check("a_l recurrence equals enumeration, l = 1..8, three values of mu", ok)
ok = all(sum(v * mu**k for k, v in poly_brute(m, True).items()) == ring_c(mu, m)
         for mu in (Fr(1, 5), Fr(3, 7), Fr(8, 15)) for m in (2, 4, 8))
check("full ring m = 2, 4, 8 equals the sum of m-th powers of the two roots", ok)

head("Lemma S5 (contraction outside the window)")
a = runs_a(Fr(1, 5), 4)
check("a_1..a_4 = 13/125, 17/625, 477/78125, 109/78125 at rho = 1/3",
      mu_of(Fr(1, 3)) == Fr(1, 5) and a[1:] == [Fr(13, 125), Fr(17, 625), Fr(477, 78125), Fr(109, 78125)])
q = [3**l * a[l] for l in range(5)]
check("q_0 > q_1 > q_2, theta = q_4 = 8829/78125, q_1^2 < theta, (9 c_2)^4 < theta",
      q[0] > q[1] > q[2] and q[4] == THETA and q[1]**2 < THETA and (9 * ring_c(Fr(1, 5), 2))**4 < THETA,
      "q_1^2 = %.4f, theta = %.6f, ring = %.4f" % (q[1]**2, THETA, (9 * ring_c(Fr(1, 5), 2))**4))
check("theta < lambda", THETA < LAM[0], "lambda in [%.12f, %.12f]" % LAM)
r4 = 81 * ring_c(Fr(1, 5), 4)
check("the full ring Z_4 is the exception that makes m >= 8 necessary: its ratio exceeds lambda", r4 == Fr(85617, 390625) and r4 > LAM[1],
      "ratio %.5f" % r4)

head("Lemma S3 and Lemma S4 (no return, stage matrix) by enumeration")


def bits(T, n):
    return [j for j in range(n) if T >> j & 1]


def in_window(T, n):
    return any(all((x - s) % n <= 2 for x in bits(T, n)) for s in range(n)) and T > 0


def shape_of(T, n):
    b = bits(T, n)
    for i, s in enumerate(SHAPES):
        if any(sorted((x + t) % n for x in s) == b for t in range(n)):
            return i
    return None


def one_stage(Tmask, m, w=None):
    n = 2 * m
    p = np.zeros(2**m, dtype=np.int64)
    p[Tmask] = 1
    p, den = lift(p, m), 1
    for part in order(n):
        for e in part:
            p, den = fwd(p, n, e, w), den * 5
    return p, den


WIN = {n: np.array([in_window(T, n) for T in range(2**n)]) for n in (2, 4, 8, 16)}
ok, n_out = True, 0
for m in (2, 4, 8):
    for T in range(1, 2**m):
        if not WIN[m][T]:
            n_out += 1
            if m < 8 or n_out % 7 == 0:
                p, _ = one_stage(T, m)
                ok &= not np.any(p[WIN[2 * m]] > 0)
check("no support outside a window of three reaches a window in one stage (n = 4, 8, sample of n = 16)", ok)
row_ok = True
sh16 = np.array([-1 if not WIN[16][T] else shape_of(T, 16) for T in range(2**16)])
for i, s in enumerate(SHAPES):
    p, den = one_stage(sum(1 << (x + 2) for x in s), 8)
    row_ok &= all(Fr(int(p[sh16 == j].sum()), den) == M[i][j] for j in range(4))
check("stage matrix M = P1 v1^T + P2 v2^T equals enumeration at n = 16", row_ok)
G = [[dot(V1, P1), dot(V1, P2)], [dot(V2, P1), dot(V2, P2)]]
tr, det = G[0][0] + G[1][1], G[0][0] * G[1][1] - G[0][1] * G[1][0]
check("trace 131/625, determinant 314/78125, so lambda = (131 + 3 sqrt(1209))/1250",
      G == [[Fr(23, 125), Fr(54, 125)], [Fr(1, 625), Fr(16, 625)]] and tr == Fr(131, 625)
      and det == Fr(314, 78125) and Fr(131**2 - 9 * 1209, 1250**2) == det and Fr(262, 1250) == tr)

KMAX, BITS = 8, 1500
XVAR, MASK = 1 << BITS, (1 << (BITS * (KMAX + 1))) - 1


class MPS:
    def __init__(self, mode):
        self.poly = mode == "poly"
        self.A0 = np.array([[1 if self.poly else 3]], dtype=object)
        self.A1 = np.array([[XVAR if self.poly else mode]], dtype=object)
        self.s = 1 if self.poly else 3
        self.R, self.t = np.array([1], dtype=object), 1
        self.l = 0

    def red(self, X):
        return X & MASK if self.poly else X

    def step(self):
        A0, A1, D = self.A0, self.A1, self.A0.shape[0]
        a11 = self.red(A1.dot(A1))
        act = 5 * (self.red(A1.dot(A0)) + self.red(A0.dot(A1)) + 3 * a11)
        ina = 25 * self.red(A0.dot(A0))
        act5, ina5 = act // 5, ina // 5
        B0, B1 = np.zeros((2 * D, 2 * D), dtype=object), np.zeros((2 * D, 2 * D), dtype=object)
        B0[:D, :D], B0[D:, :D] = ina, act
        B1[:D, :D], B1[:D, D:] = act5, ina5 + 3 * act5
        B1[D:, :D], B1[D:, D:] = act5, 4 * act5
        snew = 25 * self.s**2
        self.R = np.concatenate([snew * self.R, self.red(act.dot(self.R))])
        self.A0, self.A1, self.s, self.t, self.l = B0, B1, snew, self.t * snew, self.l + 1

    def val(self, v, den):
        if not self.poly:
            return Fr(int(v), den)
        v = int(v)
        if den.bit_length() + 20 > BITS:
            raise OverflowError("raise BITS")
        return [Fr((v >> (BITS * k)) & (XVAR - 1), den * 3**k) for k in range(1, KMAX + 1)]

    def ring2(self):
        a = np.sum(self.A1 * self.A0.T)
        b = np.sum(self.A1 * self.A1.T)
        return self.val((2 * a + 3 * b) & MASK if self.poly else 2 * a + 3 * b, 5 * self.s**2)

    def ring2_next(self):
        A0, A1 = self.A0, self.A1
        a11 = self.red(A1.dot(A1))
        act5 = self.red(A1.dot(A0)) + self.red(A0.dot(A1)) + 3 * a11
        ina5, act = 5 * self.red(A0.dot(A0)), 5 * act5
        u = ina5 + 3 * act5
        a = np.sum(act5 * (5 * ina5).T) + np.sum(u * act.T)
        b = 17 * np.sum(act5 * act5.T) + 2 * np.sum(u * act5.T)
        return self.val((2 * a + 3 * b) & MASK if self.poly else 2 * a + 3 * b, 5 * (25 * self.s**2)**2)

    def shapes(self):
        A0R1 = [self.red(self.A1.dot(self.R))]
        v1 = A0R1[0]
        v11 = self.red(self.A1.dot(v1))
        v01 = self.red(self.A0.dot(v1))
        v101, v111 = self.red(self.A1.dot(v01)), self.red(self.A1.dot(v11))
        s, t = self.s, self.t
        return [self.val(v1[0], s * t), self.val(v11[0], s**2 * t), self.val(v101[0], s**3 * t), self.val(v111[0], s**3 * t)]

    def shapes_ring8(self):
        out = []
        Z = np.array(self.A0)
        for sh in SHAPES:
            X = self.A1 if 0 in sh else self.A0
            for j in range(1, 8):
                X = X.dot(self.A1 if j in sh else self.A0)
            out.append(self.val(np.trace(X), self.s**8))
        return out


head("Lemma S9 (exact evaluation by matrix products)")
LT = 8
V, X, F2, X2 = {}, {}, {}, {}
one, two = MPS(1), MPS(2)
ring_ok = True
for l in range(LT):
    V[l + 1], F2[l + 1] = one.ring2(), two.ring2()
    if l <= 7:
        X[l], X2[l] = one.shapes(), two.shapes()
    if l <= 3:
        ring_ok &= one.shapes_ring8() == X[l]
    if l < LT - 1:
        if l == 3:
            ring_ok2 = one.ring2_next()
        one.step()
        two.step()
        if l == 3:
            ring_ok2 = ring_ok2 == one.ring2()
V[LT + 1] = one.ring2_next()
LY = 7
E, Y = {}, {}
pol = MPS("poly")
for l in range(LY):
    E[l + 1], Y[l] = pol.ring2(), pol.shapes()
    if l < LY - 1:
        pol.step()
del one, two, pol
check("window values on the ring Z_8 equal the line values, l = 0..3; both formulas for V agree at N = 32", ring_ok and ring_ok2)
ok = True
for L in (1, 2, 3, 4):
    e = brute(2**L)
    ok &= sum(e) == V[L] and sum(2**(k + 1) * v for k, v in enumerate(e)) == F2[L]
    ok &= (e + [Fr(0)] * KMAX)[:KMAX] == E[L]
    ok &= sum(3**(k + 1) * v for k, v in enumerate(e)) == 1
check("V, F(2), E_1..E_8 at N = 2, 4, 8, 16 equal a full enumeration of the gate-by-gate walk", ok,
      "V = " + ", ".join("%.8g" % V[L] for L in (1, 2, 3, 4)))
ok = all(sum(Y[l][i]) == X[l][i] for l in (0, 1) for i in range(4))
ok &= all(X[l][i] * Fr(996, 1000) <= sum(Y[l][i]) < X[l][i] for l in (4, 5, 6) for i in (0, 1))
ok &= all(Y[l + 1][i][k] >= sum(M[i][j] * Y[l][j][k] for j in range(4)) for l in range(6) for i in range(4) for k in range(KMAX))
check("order parts of x_l: they add up to x_l where all orders are at most 8, and y_{l+1} >= M y_l", ok)
ok = all(X[l + 1][i] >= mv(M, X[l])[i] for l in range(7) for i in range(4))
check("x_{l+1} >= M x_l componentwise, l = 0..6", ok)

p8, d8 = law(8)
P = [Fr(0)] * 4
for T in range(1, 256):
    s = shape_of(T, 8)
    if s is not None:
        P[s] += Fr(int(p8[T]), d8)
b = {l: [u - v for u, v in zip(X[l + 1], mv(M, X[l]))] for l in range(7)}
o = {l: V[l + 3] - dot(P, X[l]) for l in range(7)}
check("b_{l+1} <= theta b_l and o_{l+1} <= theta o_l on the computed stages",
      all(b[l + 1][i] <= THETA * b[l][i] for l in range(6) for i in range(4)) and all(o[l + 1] <= THETA * o[l] for l in range(6)))
check("all entries of eta are positive", min(P) > 0, ", ".join("%.6f" % x for x in P))
TEX["eta"] = P


def solve(A, y):
    n = len(y)
    B = [list(r) + [v] for r, v in zip(A, y)]
    for i in range(n):
        p = next(r for r in range(i, n) if B[r][i] != 0)
        B[i], B[p] = B[p], B[i]
        B[i] = [v / B[i][i] for v in B[i]]
        for r in range(n):
            if r != i:
                B[r] = [u - B[r][i] * v for u, v in zip(B[r], B[i])]
    return [r[n] for r in B]


MT = [[M[i][j] - (THETA if i == j else 0) for j in range(4)] for i in range(4)]
ER = solve(MT, RV)
check("(M - theta) e = s has a positive solution for s = (1015, 108, 1, 1)", min(ER) > 0)


def tail(bJ, oJ):
    e0 = solve(MT, bJ)
    d = max(Fr(0), (oJ - dot(P, e0)) / dot(P, ER))
    e = [u + d * v for u, v in zip(e0, ER)]
    assert all(u - THETA * v >= w for u, v, w in zip(mv(M, e), e, bJ)) and dot(P, e) >= oJ
    return e


N0 = 2


def tests(x):
    out = []
    for n in range(N0 + 1):
        out.append(dot(P, x))
        if n < N0:
            x = mv(M, x)
    return out + [dot(V1, x), dot(V2, x)]


def best_beta(yJ, xJ, bJ, oJ):
    den = tests([a + b for a, b in zip(xJ, tail(bJ, oJ))])
    assert min(den) > 0
    return min(u / v for u, v in zip(tests(yJ), den))


def compare(beta, yJ, xJ, bJ, oJ):
    return best_beta(yJ, xJ, bJ, oJ) >= beta


head("Theorem S1 (i) (two-sided constants for V / lambda^L)")
tau = tuple((x - Fr(23, 125)) * Fr(125, 54) for x in LAM)
J = 5
TEX[5] = (X[J], b[J], tail(b[J], o[J]), o[J])
xlo, xhi = X[J], [u + v for u, v in zip(X[J], tail(b[J], o[J]))]
lo_all, hi_all = [], []
for n in range(1, N0 + 1):
    xlo, xhi = mv(M, xlo), mv(M, xhi)
    lo_all.append(dot(P, xlo) / LAM[1]**(J + 3 + n))
    hi_all.append(dot(P, xhi) / LAM[0]**(J + 3 + n))
cl = min(dot(V1, xlo), dot(V2, xlo) / tau[1])
ch = max(dot(V1, xhi), dot(V2, xhi) / tau[0])
lo_all.append(cl * (dot(P, P1) + tau[0] * dot(P, P2)) / LAM[1]**(J + 4 + N0))
hi_all.append(ch * (dot(P, P1) + tau[1] * dot(P, P2)) / LAM[0]**(J + 4 + N0))
lo_inf, hi_inf = min(lo_all), max(hi_all)
lows = [V[L] / LAM[1]**L for L in range(1, 10)] + [lo_inf]
highs = [V[L] / LAM[0]**L for L in range(1, 10)] + [hi_inf]
check("2.480 <= V/lambda^L <= 2.483 for every N >= 512", lo_inf >= Fr(2480, 1000) and hi_inf <= Fr(2483, 1000))
check("1.06 lambda^L <= V <= 2.64 lambda^L for every L >= 1", min(lows) >= Fr(106, 100) and max(highs) <= Fr(264, 100),
      "V/lambda^L = " + ", ".join("%.4f" % x for x in lows[:9]) + "; all N >= 512 in [%s, %s]" % (down(lo_inf), up_(hi_inf)))

head("Lemma S6, Theorem S1 (ii) (r(rho) and the constant at z = 2)")


def r2(rho):
    m_ = mu_of(rho)
    return Fr(23, 25) * m_**2 + Fr(2, 25) * m_


check("r(2/3) <= 0.552, r(0.552) <= 0.427, r(0.427) <= 1/3, so three stages turn z = 2 into z = 1",
      r2(Fr(2, 3)) <= Fr(552, 1000)**2 and r2(Fr(552, 1000)) <= Fr(427, 1000)**2 and r2(Fr(427, 1000)) <= Fr(1, 9))
rho = Fr(98, 100)
check("1 - r(rho) >= 1.5 (1 - rho) for rho >= 0.98, and log(1/lambda) < 4.2 log(1.5)",
      (5 + 3 * rho) * (1 + Fr(23, 25) * mu_of(rho)) / 10 >= Fr(3, 2) and LAM[0]**5 * Fr(3, 2)**21 > 1)
C2 = max(F2[L] / V[L] for L in range(1, 9))
J = 6
TEX["6z"] = (X2[J], b[J - 3], tail(b[J - 3], o[J - 3]), o[J - 3])
CLAIMS.append(("C2", C2, 2**[L for L in range(1, 9) if F2[L] / V[L] == C2][0], 1 / best_beta(X[J], X2[J], b[J - 3], o[J - 3]), "at least 512"))
check("F_L(2) <= 14.3 V at every size",
      C2 <= Fr(143, 10) and compare(Fr(10, 143), X[J], X2[J], b[J - 3], o[J - 3]),
      "values N = 2..256: " + ", ".join("%.3f" % (F2[L] / V[L]) for L in range(1, 9)) + "; bound for N >= 512: %s" % up_(CLAIMS[-1][3], 3))

head("Theorem S1 (v) (share of the orders <= k at every size)")
cum = lambda e, k: sum(e[:k])
J = 4
TEX[4] = (X[J], b[J], tail(b[J], o[J]), o[J])
claims = {1: Fr(310, 1000), 2: Fr(617, 1000), 3: Fr(802, 1000), 4: Fr(906, 1000), 5: Fr(956, 1000), 6: Fr(981, 1000), 7: Fr(992, 1000), 8: Fr(996, 1000)}
for k in range(1, 9):
    sh = {L: cum(E[L], k) / V[L] for L in range(1, LY + 1)}
    bmin = min(sh.values())
    at = [2**L for L in sh if sh[L] == bmin][0]
    yJ = [cum(y, k) for y in Y[J]]
    if k <= 6:
        TEX["y%d" % k] = yJ
        CLAIMS.append(("k%d" % k, bmin, at, best_beta(yJ, X[J], b[J], o[J]), "at least 128"))
    check("orders <= %d carry at least %.1f percent at every N = 2^L" % (k, 100 * claims[k]),
          bmin >= claims[k] and compare(bmin if k < 8 else claims[k], yJ, X[J], b[J], o[J]),
          ("minimum over all sizes %s, attained at N = %d" % (down(bmin, 5), at) if k < 8 else "no attained minimum claimed")
          + "; N = 8, 16, 32, 64, 128: %s" % ", ".join("%.4f" % sh[L] for L in (3, 4, 5, 6, 7)))
ROWS = {3: "0.3100 0.6170 0.8131 0.9261 0.9766 0.9951", 4: "0.3172 0.6194 0.8022 0.9064 0.9567 0.9812",
        5: "0.3269 0.6344 0.8156 0.9157 0.9619 0.9837", 6: "0.3297 0.6387 0.8197 0.9188 0.9640 0.9849",
        7: "0.3303 0.6397 0.8206 0.9195 0.9644 0.9851"}
LAST = "0.3304 0.6399 0.8208 0.9197 0.9646 0.9852"
check("rows N = 8..128 of Table S1 are the exact values, rounded",
      all(rnd(cum(E[L], k) / V[L]) == ROWS[L].split()[k - 1] for L in ROWS for k in range(1, 7)))
mass4 = {L: sum(3**k * E[L][k - 1] for k in range(1, 5)) for L in range(3, 8)}
print("     share of the squared coefficients on strings of weight <= 4, N = 8..128: " + ", ".join("%.5f" % mass4[L] for L in mass4))
check("strings of weight <= 4 hold less than 1 percent of the squared coefficients at N = 32", mass4[5] < Fr(1, 100))
for L in (3, 4, 5, 6, 7):
    print("     N = %3d, single orders 1..6: %s" % (2**L, ", ".join("%.4f" % (E[L][k] / V[L]) for k in range(6))))
J = 6
TEX[6] = (X[J], b[J], tail(b[J], o[J]), o[J])
print("     enclosures valid for every N >= 512 and for the limit:")
okw = True
for k in range(1, 9):
    yl = [cum(y, k) for y in Y[J]]
    lo = best_beta(yl, X[J], b[J], o[J])
    hi = 1 - best_beta([x - y for x, y in zip(X[J], yl)], X[J], b[J], o[J])
    s7 = cum(E[7], k) / V[7]
    okw &= 0 < hi - lo < Fr(1, 10000) and abs(s7 - lo) < Fr(1, 1000) and abs(s7 - hi) < Fr(1, 1000)
    if k <= 6:
        okw &= Fr(LAST.split()[k - 1]) - lo <= Fr(1, 10000) and hi - Fr(LAST.split()[k - 1]) <= Fr(1, 10000)
    print("       orders <= %d: [%s, %s]" % (k, down(lo, 5), up_(hi, 5)))
for k in range(1, 7):
    yk = [y[k - 1] for y in Y[J]]
    lo = best_beta(yk, X[J], b[J], o[J])
    hi = 1 - best_beta([x - y for x, y in zip(X[J], yk)], X[J], b[J], o[J])
    print("       order    %d: [%s, %s]" % (k, down(lo, 5), up_(hi, 5)))
check("enclosures of the cumulative shares: width below 0.0001, within 0.0001 of the last row of Table S1", okw)

head("Lemma S7, Lemma S8 (weights along a path)")
ok, tight = True, 0
h = np.array([-1, 1], dtype=np.int64)
for n in (2, 4, 8, 16):
    m = n // 2
    g = lift(h + 1, m) - 1
    for part in order(n):
        for (x, y) in part:
            a_, b_ = 1 << x, 1 << y
            idx = np.arange(2**n)
            base = idx & ~(a_ | b_)
            best = np.maximum(np.maximum(g[base | a_], g[base | b_]), g[base | a_ | b_])
            best = np.where(best >= 0, np.maximum(best, PC[n]), -1)
            g = np.where(idx == base, g, best)
    h = g
    reach = h > 0
    ok &= bool(np.all(h[reach] <= 4 * PC[n][reach]))
    win = reach & WIN[n]
    ok &= bool(np.all(h[win] <= 4))
    tight = max(tight, int(h[reach & (PC[n] == 1)].max()))
check("every path to S has weight <= 4|S|, and <= 4 if S lies in a window (N = 2..16, printed gate order)", ok and tight == 4)

ok = True
for m in (2, 4):
    n = 2 * m
    for T in range(1, 2**m):
        g = np.full(2**m, -1, dtype=np.int64)
        g[T] = PC[m][T]
        g = lift(g + 1, m) - 1
        for part in order(n):
            for (x, y) in part:
                a_, b_ = 1 << x, 1 << y
                idx = np.arange(2**n)
                base = idx & ~(a_ | b_)
                best = np.maximum(np.maximum(g[base | a_], g[base | b_]), g[base | a_ | b_])
                best = np.where(best >= 0, np.maximum(best, PC[n]), -1)
                g = np.where(idx == base, g, best)
        reach = g > 0
        ok &= bool(np.all(g[reach] <= 2 * np.maximum(PC[m][T], PC[n][reach])))
check("within a stage the weight never exceeds 2 max(|T|, |S|) (n = 4, 8)", ok)

head("Theorem S1 (iv), cutoffs 1, 2, 3 (stage matrices with deletion)")


def enum_matrix(w, rule):
    out = [[Fr(0)] * 4 for _ in range(4)]
    for i, s in enumerate(SHAPES):
        if len(s) > w:
            continue
        for ch in itertools.product((0, 1, 2), repeat=len(s)):
            U = set()
            for j, x in zip(s, ch):
                if x != 1:
                    U.add(2 * j - 1)
                if x != 0:
                    U.add(2 * j)
            if len(U) > w:
                continue
            pairs = sorted({u // 2 for u in U})
            for ch2 in itertools.product((0, 1, 2), repeat=len(pairs)):
                S, new = set(), []
                for c, x in zip(pairs, ch2):
                    z_ = {2 * c} if x == 0 else {2 * c + 1} if x == 1 else {2 * c, 2 * c + 1}
                    S |= z_
                    new.append(len(z_))
                old = [len(U & {2 * c, 2 * c + 1}) for c in pairs]
                if len(S) > w:
                    continue
                if rule == "any" and sum(map(max, old, new)) > w:
                    continue
                if rule == "print" and any(sum(old[:t]) + sum(new[t:]) > w for t in range(len(pairs))):
                    continue
                q0 = min(S)
                sh = tuple(sorted(x - q0 for x in S))
                if sh in SHAPES:
                    c3 = sum(1 for x in ch if x == 2) + sum(1 for x in ch2 if x == 2)
                    out[i][SHAPES.index(sh)] += Fr(3**c3, 5**(len(ch) + len(ch2)))
    return out


def radius(A):
    return max(abs(np.linalg.eigvals(np.array([[float(x) for x in r] for r in A]))))


Mw = {w: enum_matrix(w, "ends") for w in (1, 2, 3, 4)}
check("no deletion inside the window at w = 4: M_4 = M for every gate order", Mw[4] == M and enum_matrix(4, "any") == M)
G2 = [[Fr(23, 125), Fr(36, 125)], [Fr(1, 625), Fr(4, 625)]]
G3 = [[Fr(23, 125), Fr(54, 125)], [Fr(1, 625), Fr(62, 3125)]]
P22 = [Fr(3, 5), Fr(2, 25), Fr(1, 25), Fr(0)]
V22 = [Fr(0), Fr(1, 25), Fr(2, 25), Fr(0)]
P23 = [Fr(3, 5), Fr(8, 25), Fr(1, 25), Fr(2, 125)]
ok = Mw[1][0][0] == Fr(4, 25) and sum(sum(r) for r in Mw[1]) == Fr(4, 25)
ok &= Mw[2] == [[P1[i] * V1[j] + P22[i] * V22[j] for j in range(4)] for i in range(4)]
ok &= Mw[3] == [[P1[i] * V1[j] + P23[i] * V2[j] for j in range(4)] for i in range(4)]
ok &= G2 == [[dot(V1, P1), dot(V1, P22)], [dot(V22, P1), dot(V22, P22)]]
ok &= G3 == [[dot(V1, P1), dot(V1, P23)], [dot(V2, P1), dot(V2, P23)]]
check("rank-two forms of M_1, M_2, M_3 (deletion at the ends of the sublayers) equal enumeration", ok)
check("order of the gates is irrelevant inside the window for w = 1, 2", all(Mw[w] == enum_matrix(w, "any") for w in (1, 2)))


def root_le(G_, x):
    t, d = G_[0][0] + G_[1][1], G_[0][0] * G_[1][1] - G_[0][1] * G_[1][0]
    return x * x - t * x + d >= 0 and 2 * x >= t


check("lambda_1 = 4/25, lambda_2 in (0.18655, 0.18656), lambda_3 in (0.18810, 0.18811), all below lambda and above theta",
      root_le(G2, Fr(18656, 10**5)) and not root_le(G2, Fr(18655, 10**5)) and root_le(G3, Fr(18811, 10**5))
      and not root_le(G3, Fr(18810, 10**5)) and Fr(18811, 10**5) < LAM[0] and Fr(4, 25) > THETA,
      "lambda_2 = %.7f, lambda_3 = %.7f; w = 3 with the printed gate order %.7f, worst order %.7f"
      % (radius(Mw[2]), radius(Mw[3]), radius(enum_matrix(3, "print")), radius(enum_matrix(3, "any"))))

head("Theorem S1 (iv), (v), cutoffs >= 4 (explicit kept share)")


def walk_dict(N, w):
    p, den, n = {1: 1}, 1, 2
    while n <= N:
        p = {sum(1 << (2 * j) for j in range(n // 2) if T >> j & 1): c for T, c in p.items()}
        for part in order(n):
            for (x, y) in part:
                a_, b_ = 1 << x, 1 << y
                q, act, den = {}, {}, den * 5
                for T, c in p.items():
                    if T & (a_ | b_):
                        r_ = T & ~(a_ | b_)
                        act[r_] = act.get(r_, 0) + c
                    else:
                        q[T] = 5 * c
                for r_, c in act.items():
                    k = bin(r_).count("1")
                    if k + 1 <= w:
                        q[r_ | a_] = q[r_ | b_] = c
                    if k + 2 <= w:
                        q[r_ | a_ | b_] = 3 * c
                p = q
        n *= 2
    tot = {}
    for T, c in p.items():
        k = bin(T).count("1")
        tot[k] = tot.get(k, 0) + c
    return sum(Fr(c, den * 3**k) for k, c in tot.items())


class Kept:
    def __init__(self, w):
        self.w, self.memo, self.leaf = w, {}, {}
        for n1 in range(w + 1):
            for n2 in range((w - n1) // 2 + 1):
                room = min(n1, w - n1 - 2 * n2)
                self.leaf[n1, n2] = sum(math.comb(n1, j) * Fr(2, 3)**(n1 - j) * Fr(1, 3)**j for j in range(room + 1)) / 5**(n1 + n2)

    @staticmethod
    def canon(S, n):
        if n is None:
            S = sorted(S)
            return min(tuple(x - S[0] for x in S), tuple(S[-1] - x for x in reversed(S)))
        return min(tuple(sorted((x - s) % n for x in Q)) for Q in (S, [-x for x in S]) for s in Q)

    def cells(self, T, m):
        st = {(): 1}
        for t, j in enumerate(T):
            left, new = len(T) - t - 1, {}
            for U, c in st.items():
                for add, c2 in (((j - 1,), 1), ((j,), 1), ((j - 1, j), 3)):
                    if sum(u for _, u in U) + len(add) + left <= self.w:
                        D = dict(U)
                        for i in add:
                            i = i if m is None else i % m
                            D[i] = D.get(i, 0) + 1
                        key = tuple(sorted(D.items()))
                        new[key] = new.get(key, 0) + c * c2
            st = new
        return st

    def R(self, l, T, m=None):
        T = self.canon(T, m)
        if l == 0:
            return Fr(1, 3**len(T))
        if (l, T, m) in self.memo:
            return self.memo[l, T, m]
        st, w, res = self.cells(T, m), self.w, {}
        if l == 1:
            for U, c in st.items():
                n2 = sum(u - 1 for _, u in U)
                res[len(U) - n2, n2] = res.get((len(U) - n2, n2), 0) + c
            val = sum(c * self.leaf[k] for k, c in res.items()) / 5**len(T)
        else:
            for U, c in st.items():
                opt = [((), w - sum(u for _, u in U), c * 5**(w - len(U)))]
                for i, u in U:
                    nx = []
                    for S, room, cc in opt:
                        nx += [(S + (2 * i,), room, cc), (S + (2 * i + 1,), room, cc)]
                        if room >= 2 - u:
                            nx.append((S + (2 * i, 2 * i + 1), room - 2 + u, 3 * cc))
                    opt = nx
                for S, _, cc in opt:
                    res[S] = res.get(S, 0) + cc
            g, n = {}, None if m is None else 2 * m
            for S, c in res.items():
                S = self.canon(S, n)
                g[S] = g.get(S, 0) + c
            vals = [(c, self.R(l - 1, S, n)) for S, c in g.items()]
            D = 1
            for _, v in vals:
                D = D * v.denominator // math.gcd(D, v.denominator)
            val = Fr(sum(c * v.numerator * (D // v.denominator) for c, v in vals), D * 5**(w + len(T)))
        self.memo[l, T, m] = val
        return val


def any_order_step(p, m, w):
    out = {}
    for T, pr in p.items():
        for ch in itertools.product((0, 1, 2), repeat=len(T)):
            U = {(2 * j - 1) % (2 * m) for j, x in zip(T, ch) if x != 1} | {2 * j for j, x in zip(T, ch) if x != 0}
            if len(U) > w:
                continue
            cells = sorted({u // 2 for u in U})
            old = [len(U & {2 * c, 2 * c + 1}) for c in cells]
            for ch2 in itertools.product((0, 1, 2), repeat=len(cells)):
                if sum(max(u, 1 + x // 2) for u, x in zip(old, ch2)) > w:
                    continue
                S = tuple(y for c, x in zip(cells, ch2) for y in ((2 * c,), (2 * c + 1,), (2 * c, 2 * c + 1))[x])
                out[S] = out.get(S, 0) + pr * Fr(3**(ch.count(2) + ch2.count(2)), 5**(len(ch) + len(ch2)))
    return out


w3 = lambda p: sum(v * Fr(1, 3**len(S)) for S, v in p.items())
R4, R6 = Kept(4), Kept(6)
ok = all(R4.R(2, T, 4) == w3(any_order_step(any_order_step({T: Fr(1)}, 4, 4), 8, 4)) for T in ((0,), (0, 1), (0, 2), (0, 1, 2)))
ok &= all(R6.R(1, T, 8) == w3(any_order_step({T: Fr(1)}, 8, 6)) for T in ((0, 1, 2, 4), (0, 1, 3, 6), (0, 2, 4, 6), (0, 1, 2, 3, 4)))
ok &= all(R4.R(2, s) == R4.R(2, s, 8) and R6.R(2, s) == R6.R(2, s, 8) for s in SHAPES)
check("the kept average for every gate order equals an enumeration of all moves on small rings", ok)

CLAIM = {4: Fr(870, 1000), 5: Fr(933, 1000), 6: Fr(967, 1000)}
for w in (4, 5, 6):
    keep = {L: sum(brute(2**L, w)) / V[L] for L in (1, 2, 3, 4)}
    R = Kept(w)
    pw, dw = law(8, w)
    ok = all(Fr(int(pw[T]), dw) == Fr(int(p8[T]), d8) for T in range(1, 256) if WIN[8][T])
    keep[5] = sum(Fr(int(pw[T]), dw) * R.R(2, bits(T, 8), 8) for T in range(1, 256) if pw[T]) / V[5]
    y3 = [R.R(3, s) for s in SHAPES]
    keep[6] = dot(P, y3) / V[6]
    y4 = mv(M, y3)
    late = best_beta(y4, X[4], b[4], o[4])
    ok &= min(list(keep.values()) + [late]) >= CLAIM[w]
    if w < 6:
        ok &= min(list(keep.values()) + [late]) == keep[4]
    TEX["w%d" % w], TEX["keep%d" % w] = y4, [keep[L] for L in (3, 4, 5, 6)]
    CLAIMS.append(("w%d" % w, min(keep.values()), 2**[L for L in keep if keep[L] == min(keep.values())][0], late, "at least 128"))
    check("cutoff w >= %d keeps at least %.1f percent of V at every N = 2^L%s" % (w, 100 * CLAIM[w], ", minimum at N = 16" if w < 6 else ""), ok,
          "exact N = 8: %s, N = 16: %s; lower bounds N = 32: %s, N = 64: %s, N >= 128: %s"
          % tuple(down(x, 5) for x in (keep[3], keep[4], keep[5], keep[6], late)))
    if w == 4:
        y3_4 = y3

pa = {(0,): Fr(1, 5), (1,): Fr(1, 5), (0, 1): Fr(3, 5)}
pa = any_order_step(any_order_step(pa, 2, 4), 4, 4)
keep = {L: sum(c * R4.R(L - 3, T, 8) for T, c in pa.items()) / V[L] for L in (3, 4, 5)}
keep[6] = dot(P, y3_4) / V[6]
check("cutoff w >= 4 keeps at least 86 percent for every order of the gates inside the sublayers",
      min(keep.values()) >= Fr(86, 100) and compare(Fr(86, 100), mv(M, y3_4), X[4], b[4], o[4]),
      "lower bounds N = 8, 16, 32, 64: " + ", ".join("%.4f" % keep[L] for L in (3, 4, 5, 6)))

low = {w: [sum(brute(2**L, w)) / V[L] for L in (3, 4)] + [walk_dict(2**L, w) / V[L] for L in (5, 6)] for w in (1, 2, 3)}
check("two codes for the kept average agree at N = 16, cutoffs 1..4",
      all(walk_dict(16, w) == sum(brute(16, w)) for w in (1, 2, 3, 4)))
print("     kept share at N = 8, 16, 32, 64 (exact, rounded):")
for w in (1, 2, 3):
    print("       w = %d: %s" % (w, ", ".join(rnd(x) for x in low[w])))
check("printed values for cutoffs 2 and 3", [rnd(x, 3) for x in low[2]] == ["0.519", "0.527", "0.539", "0.539"]
      and [rnd(x, 3) for x in low[3]] == ["0.708", "0.725", "0.747", "0.753"])

head("Section S2.10 (gates on disjoint pairs only)")
KT = 12


def tree_step(c):
    return [(2 * c[k] + 3 * sum(c[i] * c[k - i] for i in range(k + 1))) / 5 for k in range(KT + 1)]


g_ = lambda s: (2 * s + 3 * s * s) / 5


def tree_brute(L):
    p, den = np.array([0, 1], dtype=np.int64), 1
    for n in (2**i for i in range(1, L + 1)):
        p = lift(p, n // 2)
        for j in range(0, n, 2):
            p, den = fwd(p, n, (j, j + 1), None), den * 5
    return [Fr(int(p[PC[2**L] == k].sum()), den * 3**k) for k in range(1, 2**L + 1)]


c = [Fr(0), Fr(1)] + [Fr(0)] * (KT - 1)
s1, s2, ok = Fr(1, 3), Fr(2, 3), True
for L in range(1, 8):
    c, s1, s2 = tree_step(c), g_(s1), g_(s2)
    if L <= 3:
        e = tree_brute(L)
        ok &= sum(e) == s1 and all(e[k - 1] == c[k] / 3**k for k in range(1, 2**L + 1))
    ok &= s1 >= Fr(2, 5)**L / 3 and s2 / s1 <= 2 * Fr(math.floor(math.exp(5) * 1000), 1000)
check("tree: order parts equal the enumeration for N = 2, 4, 8; V >= (2/5)^L/3 and F(2) <= 2 exp(5) V for L <= 7", ok)
cf, sf = [0.0, 1.0] + [0.0] * (KT - 1), 1 / 3
for L in range(60):
    cf, sf = tree_step(cf), g_(sf)
sh = [cf[k] / 3**k / sf for k in range(1, KT + 1)]
print("     tree, limit shares in floating point (not used in a proof), k = 1..5: %s; orders <= 4: %.4f" % (", ".join("%.4f" % x for x in sh[:5]), sum(sh[:4])))

if "--tex" in sys.argv:
    head("rows of Table S2 and Table S3")

    def row(name, v):
        p = 0
        while max(abs(x) for x in v) * 10**p < 1:
            p += 1
        print("%s & $10^{-%d}$ & %s\\\\" % (name, p, " & ".join(("$%s$" if x < 0 else "%s") % rnd(x * 10**p, 5) for x in v)))

    print("$\\eta$ & $1$ & " + " & ".join(rnd(x, 6) for x in P) + "\\\\")
    for J_, nx, nu in ((4, "$x_4$", "4"), (5, "$x_5$", "5"), (6, "$x_6$", "6"), ("6z", "$x^{(2)}_6$", "3")):
        x, u, e, oo = TEX[J_]
        print("\\midrule   %% %s, o = %.4e" % (J_, oo))
        row(nx, x)
        row("$u_%s$" % nu, u)
        row("$e$", e)
    for k in range(1, 7):
        row("$y_4$, orders $\\le%d$" % k, TEX["y%d" % k])
    for w in (4, 5, 6):
        row("$y_4$, cutoff $%d$" % w, TEX["w%d" % w])
    print()
    for k in range(1, 7):
        print("orders $\\le%d$ & " % k + " & ".join(down(cum(E[L], k) / V[L], 5) for L in range(3, 8)) + " & " + down(CLAIMS[k][3], 5) + "\\\\")
    for w in (4, 5, 6):
        print("cutoff $%d$ & " % w + " & ".join(down(x, 5) for x in TEX["keep%d" % w]) + " & -- & " + down(CLAIMS[w + 3][3], 5) + "\\\\")
    print("$F_L(2)/V$ & " + " & ".join(up_(F2[L] / V[L], 3) for L in range(3, 8)) + " & " + up_(CLAIMS[0][3], 3) + "\\\\")

head("summary")
print("%d checks, %d failed%s" % (COUNT, len(FAILS), "" if not FAILS else ": " + "; ".join(FAILS)))
sys.exit(1 if FAILS else 0)
