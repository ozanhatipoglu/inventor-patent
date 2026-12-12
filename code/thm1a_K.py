import numpy as np
rows = [(4.0, 4.0, 0.02, 0.04), (4.0, 2/3, 0.01, 0.04), (8.7, 2/3, 0.01, 0.04), (15.0, 2/3, 0.01, 0.04), (21.0, 2/3, 0.01, 0.04),
        (15.0, 1.0, 0.01, 0.04), (15.0, 0.5, 0.01, 0.04), (15.0, 4/3, 0.02, 0.04), (15.0, 4/3, 0.02, 0.05)]
delta = 0.05
for th, be, n, rho in rows:
    K = np.log((1 + th) * (1 + n * th / (be * (rho + delta - n)))) / be + (1 + 1 / be) * np.log(2 * (1 + n * th / (be * delta))) + n / (be * delta)
    print(f"theta={th:5.1f} beta={be:.2f} n={n:.2f} rho={rho:.2f}: K = {K:6.3f}, bound iota > {np.expm1(be * K / th):.3f}, reach above {be * K:.2f} steps")
