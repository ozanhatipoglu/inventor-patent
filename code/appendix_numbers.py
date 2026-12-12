import math

def s_M2(th, be, n, rho, de, k=0.0):
    Cbar = -math.log(rho + de - n) / be + (1 + 1 / be) * math.log(1 + n * th / (be * de))
    Cund = (-math.log((1 + th) * (rho + de - n + n * th / be)) / be
            - (1 + 1 / be) * math.log(1 + (1 + k) * n * th / (be * (rho + de - n)))
            - n / (n * th + be * de) - n / (be * de))
    return math.exp(be / th * (Cbar - Cund)) - 1

print("(1) crude bound s_M2 in the baseline, k = 0: %.3f" % s_M2(4, 4, 0.02, 0.04, 0.05))
print("(2) smallest k with k > (1 + theta) gamma over theta in [1.5, 10]")
for phi in (0.5, 1.0):
    ks = [(1 + th) * (1 - math.exp(-phi / th)) for th in [1.5 + 8.5 * i / 1000 for i in range(1001)]]
    print("    phi = %.1f: smallest required k %.3f (largest sampled k: 0.6)" % (phi, min(ks)))
