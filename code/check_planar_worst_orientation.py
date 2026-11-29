"""Smallest condition number at which some planar orientation needs optimal width m + 1, by bisection in kappa, against the
closed form (m + sqrt(m^2 + 1))^2 and the theorem's 4 m^2 + 1. Orientations: every direction of an integer vector with entries
up to 60 (and its perpendicular, with +-1e-7 offsets) plus a 20,000-point grid; the worst orientation sits at a rational slope.
Uses width() from check_planar_selling_width.py. Numerical, not a proof. Usage: python -I check_planar_worst_orientation.py"""
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_planar_selling_width as C

dirs = set()
for p in range(0, 61):
    for q in range(1, 61):
        if math.gcd(p, q) == 1:
            for s in (1, -1):
                a = math.atan2(s * p, q)
                for e in (-1e-7, 0.0, 1e-7):
                    dirs.add(a + e)
                    dirs.add(a + math.pi / 2 + e)
dirs |= {math.pi * i / 20000 for i in range(20000)}
dirs = sorted(dirs)


def wmax(k):
    return max(C.width(C.mat(k, th))[0] for th in dirs)


for m in range(1, 5):
    lo, hi = 4 * m * m + 1 - 0.5, 4 * m * m + 3.0
    assert wmax(lo) <= m and wmax(hi) > m, (m, wmax(lo), wmax(hi))
    for _ in range(22):
        mid = (lo + hi) / 2
        if wmax(mid) > m:
            hi = mid
        else:
            lo = mid
    cf = (m + math.sqrt(m * m + 1)) ** 2
    print("m=%d threshold in (%.6f, %.6f]  closed form (m+sqrt(m^2+1))^2 = %.6f  theorem 4m^2+1 = %d" % (m, lo, hi, cf, 4 * m * m + 1))
    sys.stdout.flush()
