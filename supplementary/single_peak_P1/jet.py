import math

def _log(v):
    return v.log() if hasattr(v, "log") else math.log(v)

class J:
    __slots__ = ("v", "d", "dd")

    def __init__(self, v, d=0, dd=0):
        self.v, self.d, self.dd = v, d, dd

    @staticmethod
    def lift(o):
        return o if isinstance(o, J) else J(o, 0 * o, 0 * o)

    def __add__(s, o):
        o = J.lift(o); return J(s.v + o.v, s.d + o.d, s.dd + o.dd)
    __radd__ = __add__

    def __neg__(s): return J(-s.v, -s.d, -s.dd)
    def __sub__(s, o): return s + (-J.lift(o))
    def __rsub__(s, o): return J.lift(o) + (-s)

    def __mul__(s, o):
        o = J.lift(o)
        return J(s.v * o.v, s.d * o.v + s.v * o.d, s.dd * o.v + 2 * s.d * o.d + s.v * o.dd)
    __rmul__ = __mul__

    def inv(s):
        i = 1 / s.v
        return J(i, -s.d * i * i, (2 * s.d * s.d * i - s.dd) * i * i)

    def __truediv__(s, o): return s * J.lift(o).inv()
    def __rtruediv__(s, o): return J.lift(o) * s.inv()

    def log(s):
        i = 1 / s.v
        return J(_log(s.v), s.d * i, s.dd * i - s.d * s.d * i * i)

def WN_derivs(u, m, th, a, b):
    U = J(u, -u, u)
    M = J(m, -th * m * m, 2 * th * th * m * m * m)
    pib = 1 - (th / (1 + th)) * U
    Dl = b + a + M
    p = M / (M + a)
    Q = 1 - p * pib + M * pib / Dl
    core = (pib.log() - Dl.log()) / th - (1 + 1 / th) * Q.log() - (1 / th) / (M + a)
    return core.d - 1, core.dd
