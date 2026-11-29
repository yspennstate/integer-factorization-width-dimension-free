"""Check inequality (2): max over the cube [-1,1]^d of x^T H x >= tr H_+, on 3,000 random symmetric matrices
in dimensions 2 to 6. The maximum over the cube is computed exactly over all faces (it can be attained in the interior
of a face). Needs numpy. Usage: python -I check_sections_lemma.py"""
import numpy as np, itertools
rng = np.random.default_rng(2)
def cubemax(H):
    d = len(H); best = -1e18
    for lab in itertools.product((-1,0,1), repeat=d):
        F = [i for i in range(d) if lab[i]==0]; X = [i for i in range(d) if lab[i]!=0]
        x = np.zeros(d); x[X] = [lab[i] for i in X]
        if F:
            HFF = H[np.ix_(F,F)]
            if np.linalg.eigvalsh(HFF).max() > 1e-12: continue
            try: xf = -np.linalg.solve(HFF, H[np.ix_(F,X)] @ x[X]) if X else np.zeros(len(F))
            except np.linalg.LinAlgError: continue
            if np.abs(xf).max() > 1+1e-9: continue
            x[F] = xf
        best = max(best, x@H@x)
    return best
worst = 1e9
for d in (2,3,4,5,6):
    for t in range(600):
        k = rng.integers(1, d+1)
        if t % 2:
            H = rng.standard_normal((d,d)); H = H+H.T
        else:
            P = rng.standard_normal((d,k)); N = rng.standard_normal((d,d))
            H = P@P.T - rng.uniform(0,20)*N@N.T
        w = np.linalg.eigvalsh(H); trp = w[w>0].sum()
        r = cubemax(H) - trp
        if r < worst: worst, wd = r, (d, trp)
print("min (cube max - tr H+):", worst, wd)
