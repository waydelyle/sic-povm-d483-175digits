#!/usr/bin/env python3
"""
Exact pure-integer rational upper bound for all Weyl-Heisenberg squared-overlap
errors (including the identity). Input decimal strings are treated as exact
rational numbers with zero floating-point operations.
"""
import sys

sys.dont_write_bytecode = True

import argparse
import os
from math import lcm
from pathlib import Path

_VERIF_DIR = os.path.dirname(os.path.abspath(__file__))
if _VERIF_DIR not in sys.path:
    sys.path.insert(0, _VERIF_DIR)

import release_guard as rg
from flint import fmpz_mat

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WITNESSES_DIR = REPO_ROOT / "witnesses"
MAX_COMMON_DENOM_DIGITS = 500


def _ceiling_scaled(num, den):
    rg.require_exact_int(num, "num", lo=0)
    rg.require_exact_int(den, "den", lo=1)
    return (num * 10**180 + den - 1) // den


def certify(path, *, bytes_cache=None):
    resolved = rg.resolve_safe_posix_path(path, allow_nonexistent_leaf=False)
    d, _k, pairs, _min_sig = rg.load_witness_json(resolved, bytes_cache=bytes_cache)
    if d < 3 or d % 2 != 1 or d != len(pairs):
        raise ValueError(f"Expected odd dimension d >= 3 matching vector length, got d={d}")

    v = [
        (
            rg.decimal_str_to_fraction(x, name=f"v[{i}].re"),
            rg.decimal_str_to_fraction(y, name=f"v[{i}].im"),
        )
        for i, (x, y) in enumerate(pairs)
    ]
    H = lcm(*(x.denominator for pair in v for x in pair))
    rg.check_int_digit_bound(H, MAX_COMMON_DENOM_DIGITS, "H")
    z = [(int(H * x), int(H * y)) for x, y in v]
    H2 = H * H
    H4 = H2 * H2
    norm = abs(sum(x * x + y * y for x, y in z) - H2)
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
        rg.require_exact_int(k, "k")
        r = (k * h) % d
        return min(r, d - r)

    denominator = (d + 1) * H4
    worst = 0
    for p in range(d):
        total = 0
        for s in range(d):
            # Fourier coefficient of the squared-overlap residual at lag s.
            a_i, b_i = idx(p + s), idx(p - s)
            total += (
                abs((d + 1) * int(R[a_i, b_i]) - H4 * ((p == 0) + (s == 0)))
                + (d + 1) * abs(int(I[a_i, b_i]))
            )
        if total > worst:
            worst = total

    ok = 10**150 * worst < denominator and 10**150 * norm < H2 and parity is not False
    name = os.path.basename(resolved)
    print(
        "PASS" if ok else "FAIL",
        name,
        f"d={d}",
        "exact norm2_error <=",
        f"{_ceiling_scaled(norm, H2)}e-180",
        "all WH squared errors incl identity <=",
        f"{_ceiling_scaled(worst, denominator)}e-180",
        "exact parity",
        parity,
        flush=True,
    )
    return ok


def run_selftest():
    rg.run_selftest()
    try:
        _ceiling_scaled(True, 1)
    except TypeError:
        pass
    else:
        raise RuntimeError("Selftest failed: bool num accepted")
    try:
        _ceiling_scaled(1, 0)
    except ValueError:
        pass
    else:
        raise RuntimeError("Selftest failed: zero den accepted")
    print("PASS integers selftest")


def main():
    parser = argparse.ArgumentParser(
        description="Exact pure-integer residual certificate for Weyl-Heisenberg SIC-POVM witnesses."
    )
    parser.add_argument(
        "targets",
        nargs="*",
        type=str,
        help="Optional witness JSON paths (default: all three repository witnesses).",
    )
    parser.add_argument(
        "--selftest",
        action="store_true",
        help="Run runtime validation and path-safety self-tests.",
    )
    args = parser.parse_args()
    if args.selftest:
        run_selftest()
        return

    bytes_cache = rg.verify_release_integrity(REPO_ROOT)
    targets = args.targets
    if not targets:
        targets = [
            str(DEFAULT_WITNESSES_DIR / "sic483.json"),
            str(DEFAULT_WITNESSES_DIR / "sic483_second.json"),
            str(DEFAULT_WITNESSES_DIR / "seed23.json"),
        ]
    if not all(certify(p, bytes_cache=bytes_cache) for p in targets):
        sys.exit(1)


if __name__ == "__main__":
    main()
