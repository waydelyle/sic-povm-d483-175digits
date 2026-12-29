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
import argparse
import json
from pathlib import Path

from flint import acb, arb, ctx

ctx.prec = 800
DEFAULT_WITNESSES_DIR = Path(__file__).resolve().parent.parent / "witnesses"


def read_vector(path):
    with open(path, "r", encoding="utf-8") as f:
        w = json.load(f)
    assert w["k"] == 1
    v = [acb(arb(a), arb(b)) for a, b in w["v"]]
    assert len(v) == w["d"]
    return v


def direct_overlap_fn(y):
    N = len(y)
    w = [(acb(2 * i) / N).exp_pi_i() for i in range(N)]
    inv2 = pow(2, -1, N)

    def D(x, z):
        shift = (x * inv2) % N
        return sum(y[(j + x) % N].conjugate() * val * w[(z * (j + shift)) % N] for j, val in enumerate(y))

    return D


def verify_alignment(sic_path, seed_path, n=23, G=(5, 379, 44, 51), anti=False):
    m = n - 2
    d = n * m
    v = read_vector(sic_path)
    s = read_vector(seed_path)
    assert len(s) == n and len(v) == d
    a, b, c, e = G
    assert (a * e - b * c) % d == 1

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
            err_seed_axis = max(err_seed_axis, abs((n - 1) * u(i * m, j * m) + (n + 1) * val**2).abs_upper())

    for i in range(m):
        for j in range(m):
            if i == 0 and j == 0:
                continue
            err_flat_axis = max(err_flat_axis, abs((n - 1) * u(i * n, j * n) - 1).abs_upper())

    h = next(i for i in range(d) if i % n == 1 and i % m == m - 1)
    parity = max(abs(t - v[(h * i) % d]).abs_upper() for i, t in enumerate(v))

    print(
        f"PASS alignment d={d} seed={n} "
        f"tested_seed_axis={n * n - 1} tested_flat_axis={m * m - 1} "
        f"max_seed_axis_scaled_err={err_seed_axis.str(10, radius=False)} "
        f"max_flat_axis_scaled_err={err_flat_axis.str(10, radius=False)} "
        f"parity_index={h} parity_err={parity.str(10, radius=False)}"
    )
    assert max(err_seed_axis, err_flat_axis, parity) < arb("1e-150")


def main():
    parser = argparse.ArgumentParser(
        description="Verify d = 483 aligned tower overlaps against seed23.json."
    )
    parser.add_argument(
        "--sic",
        type=Path,
        default=DEFAULT_WITNESSES_DIR / "sic483.json",
        help="Path to d = 483 fiducial JSON (default: witnesses/sic483.json)",
    )
    parser.add_argument(
        "--seed",
        type=Path,
        default=DEFAULT_WITNESSES_DIR / "seed23.json",
        help="Path to d = 23 seed JSON (default: witnesses/seed23.json)",
    )
    args = parser.parse_args()
    verify_alignment(args.sic, args.seed)


if __name__ == "__main__":
    main()
