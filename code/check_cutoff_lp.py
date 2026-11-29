"""Check Corollary 1.2 for m = 1 by linear programming: matrices of condition number 5 in dimensions 6, 7, 8 are
positive combinations of z z^T with z in {-1,0,1}^d (95 matrices), and two matrices of condition number above 5 are not.
Needs numpy and scipy. Usage: python -I check_cutoff_lp.py"""
import numpy as np, itertools
from scipy.optimize import linprog
rng = np.random.default_rng(5)
def gens(d, m):
    out = []
    for z in itertools.product(range(-m, m+1), repeat=d):
        z = np.array(z)
        nz = np.nonzero(z)[0]
        if len(nz) and z[nz[0]] > 0: out.append(z)
    return out
def feasible(A, G):
    d = len(A); iu = np.triu_indices(d)
    M = np.array([np.outer(z, z)[iu] for z in G]).T
    r = linprog(np.zeros(M.shape[1]), A_eq=M, b_eq=A[iu], bounds=(0, None), method="highs")
    return r.status == 0
neg = np.array([[1, 1.05], [1.05, 3.0]])
w = np.linalg.eigvalsh(neg); print("neg control 2x2 kappa=%.3f feasible(m=1)=%s" % (w[-1]/w[0], feasible(neg, gens(2, 1))))
neg6 = np.zeros((6, 6)); neg6[:2, :2] = neg; neg6[2:, 2:] = 2*np.eye(4)
w = np.linalg.eigvalsh(neg6); print("neg control 6x6 kappa=%.3f feasible(m=1)=%s" % (w[-1]/w[0], feasible(neg6, gens(6, 1))))
for d in (6, 7, 8):
    G = gens(d, 1); bad = 0; n = 40 if d < 8 else 15
    for t in range(n):
        Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
        ev = rng.uniform(1, 5, d); ev[0], ev[1] = 1.0, 5.0
        if t % 3 == 0: ev = np.array([1.0]*(d-1) + [5.0])
        if t % 3 == 1: ev = np.array([1.0] + [5.0]*(d-1))
        A = Q @ np.diag(ev) @ Q.T
        bad += not feasible(A, G)
    print("d=%d kappa=5 m=1: %d of %d infeasible (Tropp's bound needs m>=%d)" % (d, bad, n, int(np.ceil(1+0.5*np.sqrt((d-1)*5))) ))
