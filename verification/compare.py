#!/usr/bin/env python3
"""
Verify Clifford symmetry equivalence between sic483.json and sic483_second.json.
Discovers the determinant-1 symplectic relabeling in float64 and certifies all
233,289 = 483^2 centered overlaps in 800-bit flint.acb ball arithmetic.
"""
import argparse
import json
from pathlib import Path

from flint import acb, arb, ctx

ctx.prec = 800
DEFAULT_WITNESSES_DIR = Path(__file__).resolve().parent.parent / "witnesses"


def read_vector(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [acb(arb(a), arb(b)) for a, b in data["v"]]


def centered_overlaps(vec):
    n = len(vec)
    w = [(acb(2 * i) / n).exp_pi_i() for i in range(n)]
    inv2 = (n + 1) // 2
    grid = []
    for p in range(n):
        row = acb.dft([vec[(j + p) % n].conjugate() * a for j, a in enumerate(vec)])
        grid.append([row[(-q) % n] * w[(p * q * inv2) % n] for q in range(n)])
    return grid


def find_and_certify_equivalence(path_a, path_b):
    A = centered_overlaps(read_vector(path_a))
    B = centered_overlaps(read_vector(path_b))
    n = len(A)
    assert len(B) == n

    a_f = [[complex(A[p][q]) for q in range(n)] for p in range(n)]
    b_f = [[complex(B[p][q]) for q in range(n)] for p in range(n)]

    t10 = b_f[1][0]
    t01 = b_f[0][1]
    cands_10 = [(p, q) for p in range(n) for q in range(n) if abs(a_f[p][q] - t10) < 1e-12]
    cands_01 = [(p, q) for p in range(n) for q in range(n) if abs(a_f[p][q] - t01) < 1e-12]

    for x, z in cands_10:
        for y, t in cands_01:
            if (x * t - y * z) % n != 1:
                continue
            ok = True
            for i in range(0, n, 7):
                for j in range(0, n, 7):
                    if abs(a_f[(x * i + y * j) % n][(z * i + t * j) % n] - b_f[i][j]) > 1e-12:
                        ok = False
                        break
                if not ok:
                    break
            if not ok:
                continue
            for i in range(n):
                for j in range(n):
                    if abs(a_f[(x * i + y * j) % n][(z * i + t * j) % n] - b_f[i][j]) > 1e-12:
                        ok = False
                        break
                if not ok:
                    break
            if not ok:
                continue

            max_err = arb(0)
            for i in range(n):
                for j in range(n):
                    err = abs(A[(x * i + y * j) % n][(z * i + t * j) % n] - B[i][j]).abs_upper()
                    if err > max_err:
                        max_err = err
            print(
                f"PASS Clifford equivalence: det=1 matrix [[{x}, {y}], [{z}, {t}]] (mod {n}), "
                f"tested {n * n} centered overlaps, max complex discrepancy = {max_err.str(12, radius=False)}"
            )
            assert max_err < arb("1e-150")
            return

    raise ValueError("No direct determinant-1 symplectic match found")


def main():
    parser = argparse.ArgumentParser(
        description="Verify Clifford symmetry equivalence of two d = 483 fiducial vectors."
    )
    parser.add_argument(
        "first",
        nargs="?",
        type=Path,
        default=DEFAULT_WITNESSES_DIR / "sic483.json",
        help="Path to primary fiducial JSON (default: witnesses/sic483.json)",
    )
    parser.add_argument(
        "second",
        nargs="?",
        type=Path,
        default=DEFAULT_WITNESSES_DIR / "sic483_second.json",
        help="Path to secondary fiducial JSON (default: witnesses/sic483_second.json)",
    )
    args = parser.parse_args()
    find_and_certify_equivalence(args.first, args.second)


if __name__ == "__main__":
    main()
