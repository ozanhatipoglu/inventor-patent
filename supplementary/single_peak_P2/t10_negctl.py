import math, numpy as np
from certb import certify
from model_b import WNb_x
rng = np.random.default_rng(5); tried = 0; refused = 0; ex = None
while tried < 40:
    th = rng.uniform(1.5, 10); be = th * rng.uniform(2.0, 5.0); a = math.exp(rng.uniform(math.log(0.05), math.log(1.0))); b = math.exp(rng.uniform(math.log(0.05), math.log(1.0)))
    n = 0.02; de = a * n; rho = n * (1 + b); h = 1e-6
    d0 = (WNb_x(h, th, be, n, rho, de) - WNb_x(0.0, th, be, n, rho, de)) / h
    if d0 >= -1e-3: continue
    tried += 1; e = 1e-9
    r = certify(tuple(v for x in (th, be, a, b) for v in (x * (1 - e), x * (1 + e))))
    refused += (not r); ex = ex or (th, be, a, b, d0)
print(f"40 points with beta > theta and W_N'(0) < 0 (first: theta={ex[0]:.2f} beta={ex[1]:.2f} delta/n={ex[2]:.3f} (rho-n)/n={ex[3]:.3f}, W_N'(0)={ex[4]:.4f}): certifier refused {refused} of {tried}")
r = certify((1.5, 25.0, 0.05, 25.0, 0.05, 40.0, 0.05, 12.0))
print(f"one very wide box containing false points: certified = {r}")
