#!/usr/bin/env python3
"""
Independent direct-summation verification (no FFT) of the aligned d -> d(d-2)
CRT tower structure for d = 483 = 23 * 21 over seed orbit 23e (seed23.json).

Checks performed in 800-bit flint.acb ball arithmetic:
  1. All 440 = 21^2 - 1 nontrivial overlaps on the subgroup 23 Z_21^2 equal +1/22.
  2. All 528 = 23^2 - 1 nontrivial overlaps on the subgroup 21 Z_23^2 satisfy
     22 * <psi | D_{21i, 21j} | psi> = -24 * <s | D_{x, z} | s>^2 under the
     canonical symplectic transformation G = [[5, 379], [44, 51]] (mod 483).
  3. Parity symmetry v[461 * i mod 483] = v[i].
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
    d, _k, pairs, _min_sig = rg.load_witness_json(
        path, expected_d=expected_d, bytes_cache=bytes_cache
    )
    v = [acb(arb(a), arb(b)) for a, b in pairs]
    if len(v) != d:
        raise ValueError(f"Parsed vector length {len(v)} != d={d}")
    return v


def direct_overlap_fn(y):
    if type(y) is not list or len(y) < 3 or len(y) % 2 != 1:
        raise ValueError("direct_overlap_fn requires an odd-length list of >= 3 acb entries")
    N = len(y)
    w = [(acb(2 * i) / N).exp_pi_i() for i in range(N)]
    inv2 = pow(2, -1, N)

    def D(x, z):
        rg.require_exact_int(x, "x")
        rg.require_exact_int(z, "z")
        shift = (x * inv2) % N
        return sum(
            y[(j + x) % N].conjugate() * val * w[(z * (j + shift)) % N]
            for j, val in enumerate(y)
        )

    return D


def verify_alignment(
    sic_path,
    seed_path,
    n=23,
    G=(5, 379, 44, 51),
    anti=False,
    *,
    bytes_cache=None,
):
    rg.require_exact_int(n, "n", lo=3, hi=10_000)
    if n % 2 != 1:
        raise ValueError("Seed dimension n must be odd")
    rg.require_exact_bool(anti, "anti")
    if type(G) is not tuple or len(G) != 4:
        raise TypeError("G must be a 4-tuple of exact ints")
    a, b, c, e = (rg.require_exact_int(val, f"G[{idx}]") for idx, val in enumerate(G))

    m = n - 2
    d = n * m
    if (a * e - b * c) % d != 1:
        raise ValueError(f"Symplectic matrix G={G} does not have determinant 1 mod {d}")

    v = read_vector(sic_path, expected_d=d, bytes_cache=bytes_cache)
    s = read_vector(seed_path, expected_d=n, bytes_cache=bytes_cache)
    if len(s) != n or len(v) != d:
        raise ValueError("Vector dimensions do not match tower parameters")

    u = direct_overlap_fn(v)
    r = direct_overlap_fn(s)
    err_seed_axis = arb(0)
    err_flat_axis = arb(0)

    inv2_n = pow(2, -1, n)
    for i in range(n):
        for j in range(n):
            if i == 0 and j == 0:
                continue
            x = ((a * i + b * j) * m) % n
            z = ((c * i + e * j) * inv2_n) % n
            val = r(x, -z).conjugate() if anti else r(x, z)
            err = abs((n - 1) * u(i * m, j * m) + (n + 1) * val**2).abs_upper()
            if not err.is_finite():
                raise ValueError(f"Non-finite seed-axis error at ({i}, {j})")
            err_seed_axis = max(err_seed_axis, err)

    for i in range(m):
        for j in range(m):
            if i == 0 and j == 0:
                continue
            err = abs((n - 1) * u(i * n, j * n) - 1).abs_upper()
            if not err.is_finite():
                raise ValueError(f"Non-finite flat-axis error at ({i}, {j})")
            err_flat_axis = max(err_flat_axis, err)

    h = next((i for i in range(d) if i % n == 1 and i % m == m - 1), None)
    if h is None:
        raise ValueError(f"Unable to locate CRT parity index for d={d}")
    parity = max(abs(t - v[(h * i) % d]).abs_upper() for i, t in enumerate(v))
    if not parity.is_finite():
        raise ValueError("Non-finite parity residual")

    print(
        f"PASS alignment d={d} seed={n} "
        f"tested_seed_axis={n * n - 1} tested_flat_axis={m * m - 1} "
        f"max_seed_axis_scaled_err={err_seed_axis.str(10, radius=False)} "
        f"max_flat_axis_scaled_err={err_flat_axis.str(10, radius=False)} "
        f"parity_index={h} parity_err={parity.str(10, radius=False)}"
    )
    if not (max(err_seed_axis, err_flat_axis, parity) < arb("1e-150")):
        raise ValueError("Alignment residual exceeded 1e-150 certification threshold")


def run_selftest():
    rg.run_selftest()
    try:
        verify_alignment(
            str(DEFAULT_WITNESSES_DIR / "sic483.json"),
            str(DEFAULT_WITNESSES_DIR / "seed23.json"),
            n=True,
        )
    except TypeError:
        pass
    else:
        raise RuntimeError("Selftest failed: bool n was accepted")
    print("PASS alignment selftest")


def main():
    parser = argparse.ArgumentParser(
        description="Verify d = 483 aligned tower overlaps against seed23.json."
    )
    parser.add_argument(
        "--sic",
        type=str,
        default=str(DEFAULT_WITNESSES_DIR / "sic483.json"),
        help="Path to d = 483 fiducial JSON (default: witnesses/sic483.json)",
    )
    parser.add_argument(
        "--seed",
        type=str,
        default=str(DEFAULT_WITNESSES_DIR / "seed23.json"),
        help="Path to d = 23 seed JSON (default: witnesses/seed23.json)",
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
    verify_alignment(args.sic, args.seed, bytes_cache=bytes_cache)


if __name__ == "__main__":
    main()
