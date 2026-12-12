import math, sys, time, json
from flint import arb, ctx
from jet import WN_derivs
ctx.prec = 100

X1, XBAR, QR = 5e-4, 60.0, 1.25
EDGES = [0.0, X1]
while EDGES[-1] < XBAR: EDGES.append(EDGES[-1] * QR)
SC = (int, float, arb)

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

def ball(lo, hi):
    mid = 0.5 * (lo + hi); rad = 0.5 * (hi - lo) * (1 + 1e-9) + abs(mid) * 1e-15 + 1e-300
    return arb(mid, rad)

Z, ONE = arb(0), arb(1)

MAXD = 5

def nat(lo, hi, box, tail=False):
    tl, thh, al, ah, bl, bh = box
    th, a, b = ball(tl, thh), ball(al, ah), ball(bl, bh)
    if tail:
        u = ball(0.0, math.exp(-lo) * (1 + 1e-9)); m = ball(0.0, 1 / (tl * lo + 1) * (1 + 1e-9))
    else:
        X = ball(lo, hi); u = (-X).exp(); m = 1 / (th * X + 1)
    return WN_derivs(u, m, th, a, b)

def mv(lo, hi, box):
    tl, thh, al, ah, bl, bh = box
    th, a, b = ball(tl, thh), ball(al, ah), ball(bl, bh)
    X = ball(lo, hi); u = (-X).exp()
    c = (0.5 * (tl + thh), 0.5 * (al + ah), 0.5 * (bl + bh))
    w = (ball(-(thh - c[0]), thh - c[0]), ball(-(ah - c[1]), ah - c[1]), ball(-(bh - c[2]), bh - c[2]))
    cth, ca, cb = arb(c[0]), arb(c[1]), arb(c[2])
    c1, c2 = WN_derivs(u, 1 / (cth * X + 1), cth, ca, cb)
    TH, A, Bq = G(th, (ONE, Z, Z)), G(a, (Z, ONE, Z)), G(b, (Z, Z, ONE))
    g1, g2 = WN_derivs(G(u, (Z, Z, Z)), 1 / (TH * X + 1), TH, A, Bq)
    p1 = g1.g[0] * w[0] + g1.g[1] * w[1] + g1.g[2] * w[2]
    p2 = g2.g[0] * w[0] + g2.g[1] * w[1] + g2.g[2] * w[2]
    return c1, p1, c2, p2

def certify(box):
    tl, thh, al, ah, bl, bh = box
    th, a, b = ball(tl, thh), ball(al, ah), ball(bl, bh)
    A_, B_ = b + a + 1, a + 1
    eps = (1 / B_ - 1 / A_) / (1 + th)
    if not (((1 / A_) * (1 - 1 / A_) - eps * (1 / A_ - 1 / (B_ * B_))) > 0):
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
        hopeless1 = not ((arb(c1.mid()) + p1) < 0)
        hopeless2 = (not st[0]) or not ((arb(c2.mid()) + p2) < 0)
        if hopeless1 and hopeless2: return False
        mid = 0.5 * (lo + hi)
        return rec(lo, mid, depth + 1) and rec(mid, hi, depth + 1)

    for i in range(len(EDGES) - 1):
        if not rec(EDGES[i], EDGES[i + 1], 0): return False
    d1, _ = nat(EDGES[-1], None, box, tail=True)
    return bool(d1 < 0)

def bnb(box, budget, min_logw=2e-3):
    t0 = time.time(); stack = [box]; ok = []; bad = []; nev = 0
    vol = lambda B: math.log(B[1] / B[0]) * math.log(B[3] / B[2]) * math.log(B[5] / B[4])
    tot = vol(box); done = 0.0
    while stack and time.time() - t0 < budget:
        B = stack.pop(); nev += 1
        if certify(B): ok.append(B); done += vol(B); continue
        w = [math.log(B[2 * i + 1] / B[2 * i]) for i in range(3)]
        i = max(range(3), key=lambda j: w[j] * (6.0, 1.0, 1.0)[j])
        if w[i] < min_logw: bad.append(B); continue
        mid = math.sqrt(B[2 * i] * B[2 * i + 1]); L = list(B); R = list(B); L[2 * i + 1] = mid; R[2 * i] = mid
        stack += [tuple(L), tuple(R)]
    return ok, bad, stack, dict(evals=nev, secs=time.time() - t0, frac=done / tot)

BOXES = dict(near=(3.0, 6.0, 1.5, 4.0, 0.5, 2.0),
             author=(1.5, 10.0, 1 / 3, 40.0, 1 / 6, 12.0),
             hi=(10.0, 25.0, 1 / 3, 40.0, 1 / 6, 12.0),
             wide=(1.2, 30.0, 0.1, 100.0, 0.05, 50.0))

if __name__ == "__main__":
    assert (arb(-2, 1) < 0) and not (arb(0, 1) < 0) and not (arb(2, 1) < 0)
    name = sys.argv[1]; budget = float(sys.argv[2]); part = sys.argv[3] if len(sys.argv) > 3 else None
    box = BOXES[name]
    if part:
        k, K = map(int, part.split("/")); lt = math.log(box[1] / box[0])
        box = (box[0] * math.exp(lt * k / K), box[0] * math.exp(lt * (k + 1) / K)) + box[2:]
    t = time.time(); print("baseline point:", certify((4.0, 4.0, 2.5, 2.5, 1.0, 1.0)), "%.3fs, %d cells" % (time.time() - t, len(EDGES)), flush=True)
    ok, bad, left, st = bnb(box, budget)
    print(f"box {name} {part or ''} {tuple(round(v, 4) for v in box)}: certified sub-boxes {len(ok)}, failed at minimum width {len(bad)}, "
          f"unprocessed {len(left)}; evaluations {st['evals']}, {st['secs']:.0f}s, certified share of log-volume {st['frac']:.6f}", flush=True)
    if bad: print("   failing boxes (first 3):", bad[:3])
    json.dump(dict(box=box, ok=len(ok), bad=bad, left=left, stats=st), open(f"cert_{name}_{(part or 'all').replace('/', 'of')}.json", "w"))
