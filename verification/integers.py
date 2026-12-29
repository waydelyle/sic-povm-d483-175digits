#!/usr/bin/env python3
"""
Exact pure-integer rational upper bound for all Weyl-Heisenberg squared-overlap
errors (including the identity). Input decimal strings are treated as exact
rational numbers with zero floating-point operations.
"""
import json
import sys
from fractions import Fraction
from math import lcm
from pathlib import Path

from flint import fmpz_mat

DEFAULT_WITNESSES_DIR = Path(__file__).resolve().parent.parent / "witnesses"


def certify(path):
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    d = obj["d"]
    assert d % 2 == 1 and d == len(obj["v"])
    v = [(Fraction(x), Fraction(y)) for x, y in obj["v"]]
    H = lcm(*(x.denominator for pair in v for x in pair))
    z = [(int(H * x), int(H * y)) for x, y in v]
    norm = abs(sum(x * x + y * y for x, y in z) - H**2)
    parity = all(z[i] == z[(i * 461) % d] for i in range(d)) if d == 483 else None

    h = d // 2 + 1
    A = fmpz_mat(h, d)
    B = fmpz_mat(h, d)
    for a in range(h):
        for j in range(d):
            x, y = z[j - a]
            u, w = z[(j + a) % d]
            A[a, j] = x * u - y * w
            B[a, j] = x * w + y * u

    R = A * A.transpose() + B * B.transpose()
    S = B * A.transpose()
    I = S - S.transpose()

    def idx(k):
        r = (k * h) % d
        return min(r, d - r)

    denominator = (d + 1) * H**4
    worst = 0
    for p in range(d):
        total = 0
        for s in range(d):
            # Fourier coefficient of the squared-overlap residual at lag s.
            a, b = idx(p + s), idx(p - s)
            total += abs((d + 1) * int(R[a, b]) - H**4 * ((p == 0) + (s == 0))) + (d + 1) * abs(int(I[a, b]))
        if total > worst:
            worst = total

    # Print exact upper bounds rounded up to integer multiples of 10^-180.
    def ceiling(num, den):
        return (num * 10**180 + den - 1) // den

    ok = 10**150 * worst < denominator and 10**150 * norm < H**2 and parity is not False
    print(
        "PASS" if ok else "FAIL",
        path.name,
        f"d={d}",
        "exact norm2_error <=",
        f"{ceiling(norm, H**2)}e-180",
        "all WH squared errors incl identity <=",
        f"{ceiling(worst, denominator)}e-180",
        "exact parity",
        parity,
        flush=True,
    )
    return ok


def main():
    targets = [Path(p) for p in sys.argv[1:]]
    if not targets:
        targets = [
            DEFAULT_WITNESSES_DIR / "sic483.json",
            DEFAULT_WITNESSES_DIR / "sic483_second.json",
            DEFAULT_WITNESSES_DIR / "seed23.json",
        ]
    if not all(certify(p) for p in targets):
        sys.exit(1)


if __name__ == "__main__":
    main()
