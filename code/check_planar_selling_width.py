"""Planar check of the width bound against the optimal planar width.

For a 2x2 positive-definite A, Selling's reduction gives an A-obtuse superbase (v0, v1, v2), v0 + v1 + v2 = 0, and
A = sum_i w_i v_i^perp (v_i^perp)^T with w_i = -<v_{i+1}, A v_{i+2}> >= 0 (Mirebeau, SIAM J. Numer. Anal. 54 (2016),
Proposition 2.10 and Corollary 2.11). By his Theorem 1.12 the convex hull of {+-v_i^perp : w_i > 0} lies in the convex hull
of the support of every decomposition of A into positive multiples of z z^T, z integer; the sup norm is convex, so
W(A) = max{ ||v_i||_inf : w_i > 0 } is the least width of any integer factorization of A.

Checks: (1) the reconstruction is exact; (2) W(A) <= max{1, ceil(sqrt(kappa - 1) / 2)} (the main theorem, d = 2);
(3) on Tropp's A_b, W >= b / 2 (his lower bound); (4) the largest kappa seen at each width, against 4 m^2 + 1.
Usage: python -I check_planar_selling_width.py [n_random]"""
import math, random, sys


def dot(u, A, v):
    return u[0] * (A[0][0] * v[0] + A[0][1] * v[1]) + u[1] * (A[1][0] * v[0] + A[1][1] * v[1])


def selling(A):
    v = [(1, 0), (0, 1), (-1, -1)]
    for _ in range(100000):
        for i in range(3):
            j, k = (i + 1) % 3, (i + 2) % 3
            if dot(v[i], A, v[j]) > 1e-15 * (abs(A[0][0]) + abs(A[1][1])):
                a, b = v[i], v[j]
                v = [None] * 3
                v[i], v[j], v[k] = (-a[0], -a[1]), b, (a[0] - b[0], a[1] - b[1])
                break
        else:
            return v
    raise RuntimeError("Selling did not stop")


def width(A):
    v = selling(A)
    w = [-dot(v[(i + 1) % 3], A, v[(i + 2) % 3]) for i in range(3)]
    R = [[0.0, 0.0], [0.0, 0.0]]
    for i in range(3):
        p = (-v[i][1], v[i][0])
        for a in range(2):
            for b in range(2):
                R[a][b] += w[i] * p[a] * p[b]
    err = max(abs(R[a][b] - A[a][b]) for a in range(2) for b in range(2)) / max(abs(A[0][0]), abs(A[1][1]))
    tol = 1e-12 * max(w)
    W = max(max(abs(v[i][0]), abs(v[i][1])) for i in range(3) if w[i] > tol)
    return W, err


def kappa(A):
    t, d = A[0][0] + A[1][1], A[0][0] * A[1][1] - A[0][1] ** 2
    s = math.sqrt(max(t * t / 4 - d, 0.0))
    return (t / 2 + s) / (t / 2 - s)


def mat(k, th):
    c, s = math.cos(th), math.sin(th)
    return [[c * c * k + s * s, c * s * (k - 1)], [c * s * (k - 1), s * s * k + c * c]]


def main():
  n = int(sys.argv[1]) if len(sys.argv) > 1 else 200000
  random.seed(20261129)
  worst_err, viol, best = 0.0, [], {}
  for t in range(n):
      k = math.exp(random.uniform(0, math.log(2000)))
      if t % 4 == 0:  # near the cutoffs 4 m^2 + 1 from both sides
          m = random.randint(1, 20)
          k = 4 * m * m + 1 + random.uniform(-0.05, 0.05)
      A = mat(k, random.uniform(0, math.pi))
      W, err = width(A)
      kk = kappa(A)
      worst_err = max(worst_err, err)
      bound = max(1, math.ceil(math.sqrt(max(kk - 1, 0)) / 2 - 1e-12))
      if W > bound:
          viol.append((kk, W, bound, A))
      best[W] = max(best.get(W, 0.0), kk)
  print("random matrices", n, "worst relative reconstruction error %.2e" % worst_err)
  print("violations of W <= max(1, ceil(sqrt(kappa-1)/2)):", len(viol))
  for x in viol[:5]:
      print("  ", x)
  for b in range(1, 13):
      A = [[b * b + 1, b], [b, 2]]
      W, err = width(A)
      print("Tropp A_b b=%d kappa=%.4f W=%d b/2=%.1f bound=%d" % (b, kappa(A), W, b / 2, max(1, math.ceil(math.sqrt(kappa(A) - 1) / 2))))
  print("largest kappa seen with optimal width W (theorem: W = m allowed up to kappa = 4 m^2 + 1):")
  for W in sorted(best)[:12]:
      print("  W=%d max kappa seen %.3f   4W^2+1=%d" % (W, best[W], 4 * W * W + 1))


if __name__ == "__main__":
    main()
