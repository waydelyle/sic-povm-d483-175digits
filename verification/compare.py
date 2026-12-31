#!/usr/bin/env python3
"""
Verify Clifford symmetry equivalence between sic483.json and sic483_second.json.
Discovers the determinant-1 symplectic relabeling in float64 and certifies all
233,289 = 483^2 centered overlaps in 800-bit flint.acb ball arithmetic.
"""
import sys

sys.dont_write_bytecode = True

import argparse
import os
from pathlib import Path

_VERIF_DIR = os.path.dirname(os.path.abspath(__file__))
if _VERIF_DIR not in sys.path:
    sys.path.insert(0, _VERIF_DIR)

import release_guard as rg
from flint import acb, arb, ctx

ctx.prec = 800
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WITNESSES_DIR = REPO_ROOT / "witnesses"


def read_vector(path, *, expected_d=None, bytes_cache=None):
    _d, _k, pairs, _min_sig = rg.load_witness_json(
        path, expected_d=expected_d, bytes_cache=bytes_cache
    )
    return [acb(arb(a), arb(b)) for a, b in pairs]


def _coerce_strict_acb(val, idx):
    if isinstance(val, bool) or type(val).__name__ == "bool_":
        raise TypeError(f"vec[{idx}] must not be boolean")
    if isinstance(val, acb):
        if not (val.real.is_finite() and val.imag.is_finite()):
            raise ValueError(f"vec[{idx}] must be a finite acb value")
        return val
    if isinstance(val, arb):
        if not val.is_finite():
            raise ValueError(f"vec[{idx}] must be a finite arb value")
        return acb(val)
    if type(val) is int:
        rg.require_exact_int(val, f"vec[{idx}]")
        return acb(val)
    if type(val) is float:
        rg.require_finite_real(val, f"vec[{idx}]")
        return acb(arb(val))
    if type(val) is complex:
        rg.require_finite_real(val.real, f"vec[{idx}].real")
        rg.require_finite_real(val.imag, f"vec[{idx}].imag")
        return acb(arb(val.real), arb(val.imag))
    raise TypeError(f"vec[{idx}] has unsupported element type: {type(val).__name__}")


def centered_overlaps(vec):
    if type(vec) is not list or len(vec) < 3 or len(vec) % 2 != 1:
        raise ValueError("centered_overlaps requires an odd-length list of >= 3 entries")
    clean_vec = [_coerce_strict_acb(a, idx) for idx, a in enumerate(vec)]
    n = len(clean_vec)
    w = [(acb(2 * i) / n).exp_pi_i() for i in range(n)]
    inv2 = (n + 1) // 2
    grid = []
    for p in range(n):
        row = acb.dft([clean_vec[(j + p) % n].conjugate() * a for j, a in enumerate(clean_vec)])
        grid.append([row[(-q) % n] * w[(p * q * inv2) % n] for q in range(n)])
    return grid


def find_and_certify_equivalence(path_a, path_b, *, bytes_cache=None):
    vec_a = read_vector(path_a, bytes_cache=bytes_cache)
    vec_b = read_vector(path_b, bytes_cache=bytes_cache)
    if len(vec_a) != len(vec_b):
        raise ValueError(f"Dimension mismatch: {len(vec_a)} vs {len(vec_b)}")

    A = centered_overlaps(vec_a)
    B = centered_overlaps(vec_b)
    n = len(A)
    if len(B) != n:
        raise ValueError("Overlap grid dimension mismatch")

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
                    err = abs(
                        A[(x * i + y * j) % n][(z * i + t * j) % n] - B[i][j]
                    ).abs_upper()
                    if not err.is_finite():
                        raise ValueError(f"Non-finite discrepancy at ({i}, {j})")
                    if err > max_err:
                        max_err = err
            print(
                f"PASS Clifford equivalence: det=1 matrix [[{x}, {y}], [{z}, {t}]] (mod {n}), "
                f"tested {n * n} centered overlaps, "
                f"max complex discrepancy = {max_err.str(12, radius=False)}"
            )
            if not (max_err < arb("1e-150")):
                raise ValueError(
                    f"Certified complex discrepancy {max_err.str(12, radius=False)} >= 1e-150"
                )
            return

    raise ValueError("No direct determinant-1 symplectic match found")


def run_selftest():
    rg.run_selftest()
    try:
        centered_overlaps([acb(1), acb(0)])
    except ValueError:
        pass
    else:
        raise RuntimeError("Selftest failed: even-length vector accepted")
    print("PASS compare selftest")


def main():
    parser = argparse.ArgumentParser(
        description="Verify Clifford symmetry equivalence of two d = 483 fiducial vectors."
    )
    parser.add_argument(
        "first",
        nargs="?",
        type=str,
        default=str(DEFAULT_WITNESSES_DIR / "sic483.json"),
        help="Path to primary fiducial JSON (default: witnesses/sic483.json)",
    )
    parser.add_argument(
        "second",
        nargs="?",
        type=str,
        default=str(DEFAULT_WITNESSES_DIR / "sic483_second.json"),
        help="Path to secondary fiducial JSON (default: witnesses/sic483_second.json)",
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
    find_and_certify_equivalence(args.first, args.second, bytes_cache=bytes_cache)


if __name__ == "__main__":
    main()
