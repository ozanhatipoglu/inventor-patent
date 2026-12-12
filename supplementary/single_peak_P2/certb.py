import math, sys, time, json
from flint import arb, ctx
from jet import J
ctx.prec = 100
X1, XBAR, QR, MAXD = 5e-4, 60.0, 1.25, 6
EDGES = [0.0, X1]
while EDGES[-1] < XBAR: EDGES.append(EDGES[-1] * QR)
SC = (int, float, arb)
NP = 4

class G:
    __slots__ = ("v", "g")
    def __init__(self, v, g): self.v, self.g = v, g
    def __add__(s, o):
        if isinstance(o, G): return G(s.v + o.v, tuple(x + y for x, y in zip(s.g, o.g)))
        if isinstance(o, SC): return G(s.v + o, s.g)
        return NotImplemented
    __radd__ = __add__
    def __neg__(s): return G(-s.v, tuple(-x for x in s.g))
    def __sub__(s, o):
        if isinstance(o, G): return G(s.v - o.v, tuple(x - y for x, y in zip(s.g, o.g)))
        if isinstance(o, SC): return G(s.v - o, s.g)
        return NotImplemented
    def __rsub__(s, o):
        if isinstance(o, SC): return G(o - s.v, tuple(-x for x in s.g))
        return NotImplemented
    def __mul__(s, o):
        if isinstance(o, G): return G(s.v * o.v, tuple(x * o.v + s.v * y for x, y in zip(s.g, o.g)))
        if isinstance(o, SC): return G(s.v * o, tuple(x * o for x in s.g))
        return NotImplemented
    __rmul__ = __mul__
    def inv(s):
        i = 1 / s.v; i2 = -i * i
        return G(i, tuple(x * i2 for x in s.g))
    def __truediv__(s, o):
        if isinstance(o, G): return s * o.inv()
        if isinstance(o, SC): return G(s.v / o, tuple(x / o for x in s.g))
        return NotImplemented
    def __rtruediv__(s, o):
        if isinstance(o, SC): return s.inv() * o
        return NotImplemented
    def log(s):
        i = 1 / s.v
        return G(s.v.log(), tuple(x * i for x in s.g))

def WNb_derivs(u, m, th, be, a, b):
    U = J(u, -u, u)
    M = J(m, -be * m * m, 2 * be * be * m * m * m)
    pib = 1 - (th / (1 + th)) * U
    Dl = b + a + M
    p = M / (M + a)
    Q = 1 - p * pib + M * pib / Dl
    core = (pib.log() - Dl.log()) / be - (1 + 1 / be) * Q.log() - (1 / be) / (M + a)
    return core.d - th / be, core.dd

def ball(lo, hi):
    mid = 0.5 * (lo + hi); rad = 0.5 * (hi - lo) * (1 + 1e-9) + abs(mid) * 1e-15 + 1e-300
    return arb(mid, rad)

Z, ONE = arb(0), arb(1)
UNIT = [tuple(ONE if i == j else Z for i in range(NP)) for j in range(NP)]
ZERO = tuple(Z for _ in range(NP))

def nat(lo, hi, box, tail=False):
    P = [ball(box[2 * i], box[2 * i + 1]) for i in range(NP)]; th, be, a, b = P
    if tail:
        u = ball(0.0, math.exp(-lo) * (1 + 1e-9)); m = ball(0.0, 1 / (box[2] * (lo + 1 / box[1])) * (1 + 1e-9))
    else:
        X = ball(lo, hi); u = (-X).exp(); m = th / (be * (th * X + 1))
    return WNb_derivs(u, m, th, be, a, b)

def mv(lo, hi, box):
    P = [ball(box[2 * i], box[2 * i + 1]) for i in range(NP)]
    X = ball(lo, hi); u = (-X).exp()
    c = [0.5 * (box[2 * i] + box[2 * i + 1]) for i in range(NP)]
    w = [ball(-(box[2 * i + 1] - c[i]), box[2 * i + 1] - c[i]) for i in range(NP)]
    C = [arb(v) for v in c]
    c1, c2 = WNb_derivs(u, C[0] / (C[1] * (C[0] * X + 1)), *C)
    Gs = [G(P[i], UNIT[i]) for i in range(NP)]
    g1, g2 = WNb_derivs(G(u, ZERO), Gs[0] / (Gs[1] * (Gs[0] * X + 1)), *Gs)
    p1 = sum((g1.g[i] * w[i] for i in range(1, NP)), g1.g[0] * w[0]); p2 = sum((g2.g[i] * w[i] for i in range(1, NP)), g2.g[0] * w[0])
    return c1, p1, c2, p2

def certify(box):
    d1, _ = nat(0.0, 0.0, box)
    if not (d1 > 0):
        c1, p1, _, _ = mv(0.0, 0.0, box)
        if not ((c1 + p1) > 0): return False
    st = [True]
    def rec(lo, hi, depth):
        d1, d2 = nat(lo, hi, box)
        if st[0] and d2 < 0: return True
        if d1 < 0: st[0] = False; return True
        c1, p1, c2, p2 = mv(lo, hi, box)
        if st[0] and (c2 + p2) < 0: return True
        if (c1 + p1) < 0: st[0] = False; return True
        if depth >= MAXD: return False
        if (not ((arb(c1.mid()) + p1) < 0)) and ((not st[0]) or not ((arb(c2.mid()) + p2) < 0)): return False
        mid = 0.5 * (lo + hi)
        return rec(lo, mid, depth + 1) and rec(mid, hi, depth + 1)
    for i in range(len(EDGES) - 1):
        if not rec(EDGES[i], EDGES[i + 1], 0): return False
    d1, _ = nat(EDGES[-1], None, box, tail=True)
    return bool(d1 < 0)

WEIGHT = (6.0, 4.0, 1.0, 1.0)
def bnb(box, budget, min_logw=2e-3):
    t0 = time.time(); stack = [box]; ok = 0; bad = []; nev = 0
    vol = lambda B: math.prod(math.log(B[2 * i + 1] / B[2 * i]) for i in range(NP))
    tot = vol(box); done = 0.0
    while stack and time.time() - t0 < budget:
        B = stack.pop(); nev += 1
        if B[2] > B[1]: ok += 1; done += vol(B); continue
        if certify(B): ok += 1; done += vol(B); continue
        w = [math.log(B[2 * i + 1] / B[2 * i]) for i in range(NP)]; i = max(range(NP), key=lambda j: w[j] * WEIGHT[j])
        if w[i] < min_logw: bad.append(B); continue
        mid = math.sqrt(B[2 * i] * B[2 * i + 1]); L = list(B); R = list(B); L[2 * i + 1] = mid; R[2 * i] = mid
        stack += [tuple(L), tuple(R)]
    return ok, bad, stack, dict(evals=nev, secs=time.time() - t0, frac=done / tot)

if __name__ == "__main__":
    assert (arb(-2, 1) < 0) and not (arb(0, 1) < 0)
    pts = [(4.0, 4.0, 2.5, 1.0), (4.0, 2 / 3, 5.0, 3.0), (8.7, 2 / 3, 5.0, 3.0), (15.0, 2 / 3, 5.0, 3.0), (21.0, 2 / 3, 5.0, 3.0), (15.0, 1.0, 5.0, 3.0),
           (15.0, 0.5, 5.0, 3.0), (15.0, 4 / 3, 2.5, 1.0), (15.0, 1.5, 5.0, 3.0), (15.0, 3.0, 5.0, 3.0)]
    if sys.argv[1] == "points":
        for p in pts:
            t = time.time(); e = 1e-9
            r = certify(tuple(v for x in p for v in (x * (1 - e), x * (1 + e))))
            print("calibration (theta, beta, delta/n, (rho-n)/n) = (%.4g, %.4g, %.4g, %.4g): %s  %.2fs" % (*p, "CERTIFIED" if r else "not certified", time.time() - t), flush=True)
    else:
        lo, hi, budget = float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
        box = (lo, hi, 0.5, 4.0, 2.5, 5.0, 1.0, 3.0)
        ok, bad, left, st = bnb(box, budget)
        print(f"box theta in [{lo:.4g},{hi:.4g}], beta in [0.5,4] (beta<=theta), delta/n in [2.5,5], (rho-n)/n in [1,3]: certified sub-boxes {ok}, "
              f"failed at minimum width {len(bad)}, unprocessed {len(left)}; evaluations {st['evals']}, {st['secs']:.0f}s, share of log-volume {st['frac']:.5f}", flush=True)
        if bad: print("   first failing:", bad[0])
        if left: print("   example unprocessed:", left[-1])
