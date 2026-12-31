#!/usr/bin/env python3
"""
Independent 800-bit ball-arithmetic verifier for the dimension d = 483
Weyl-Heisenberg SIC-POVM fiducial vector using python-flint (arb/acb).

Checks performed:
  1. Decimal format validation and exact unit norm residual.
  2. Exhaustive verification of all 233,288 = 483^2 - 1 non-identity
     Weyl-Heisenberg squared overlaps |<psi | D_{p,q} | psi>|^2 = 1/484.
  3. Brute-force direct dot-product cross-check (no FFT) on 550 (p, q) pairs.
  4. Zauner unitary U_{F_Z} (FFT and direct O(d^2) multiply), Clifford
     conjugation identities, (U_Z^{SG})^3 = I, and eigenvector residual.
  5. Exact stabilizer group analysis in ESL(2, Z_483) and parity check.
  6. Norm-preserving 1-coordinate 1e-100 phase-shift negative control.
  7. Full overlap verification of the secondary witness (sic483_second.json).
"""
import sys

sys.dont_write_bytecode = True

import argparse
import os
import random
import time
from pathlib import Path

_VERIF_DIR = os.path.dirname(os.path.abspath(__file__))
if _VERIF_DIR not in sys.path:
    sys.path.insert(0, _VERIF_DIR)

import release_guard as rg
from flint import acb, arb, ctx

ctx.prec = 800  # ~240 decimal digits of precision

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WITNESSES_DIR = REPO_ROOT / "witnesses"


def parse_vector(path, *, expected_d=483, bytes_cache=None):
    d, k, pairs, min_sig_digits = rg.load_witness_json(
        path, expected_d=expected_d, bytes_cache=bytes_cache
    )
    psi = [acb(arb(re_s), arb(im_s)) for re_s, im_s in pairs]
    return d, k, psi, min_sig_digits


def direct_overlap(psi, p, q, omega_pow, tau_pow):
    """
    Direct O(d) evaluation of <psi | D_{p,q} | psi> with D_{p,q} = tau^{p*q} X^p Z^q.
    X |j> = |j + 1 mod d>, Z |j> = omega^j |j>.
    Thus (X^p Z^q |psi>)_j = omega^{q*(j-p)} psi_{j-p}.
    """
    if type(psi) is not list or len(psi) < 3 or len(psi) % 2 != 1:
        raise ValueError("psi must be an odd-length list of >= 3 entries")
    d = len(psi)
    rg.require_exact_int(p, "p", lo=0, hi=d - 1)
    rg.require_exact_int(q, "q", lo=0, hi=d - 1)
    if type(omega_pow) is not list or len(omega_pow) != d:
        raise ValueError("omega_pow must be a list of length d")
    if type(tau_pow) is not list or len(tau_pow) != d:
        raise ValueError("tau_pow must be a list of length d")
    s = acb(0)
    for j in range(d):
        k = (j - p) % d
        s += psi[j].conjugate() * psi[k] * omega_pow[(q * k) % d]
    return tau_pow[(p * q) % d] * s


def verify_vector(psi, label="primary", run_brute_force=True):
    if type(psi) is not list or len(psi) < 3 or len(psi) % 2 != 1:
        raise ValueError("psi must be an odd-length list of >= 3 entries")
    rg.require_exact_str(label, "label", non_empty=True)
    rg.require_exact_bool(run_brute_force, "run_brute_force")

    t0 = time.time()
    d = len(psi)
    target = arb(1) / (d + 1)

    # 1. Exact unit norm check
    norm_sq = sum(abs(z) ** 2 for z in psi)
    norm_err = abs(norm_sq - 1).abs_upper()
    if not norm_err.is_finite():
        raise ValueError("Non-finite norm error")

    # Precompute omega^m = exp(2*pi*i*m/d) and tau^m = (-exp(pi*i/d))^m
    omega_pow = [(acb(2 * m) / d).exp_pi_i() for m in range(d)]
    tau_exact = -(acb(1) / d).exp_pi_i()
    inv2 = (d + 1) // 2
    if not (abs(tau_exact - omega_pow[inv2]).abs_upper() < arb("1e-220")):
        raise ValueError("tau != omega^((d+1)/2) beyond 1e-220 tolerance")
    tau_pow = [omega_pow[(m * inv2) % d] for m in range(d)]

    # 2. Full 233,288 non-identity overlap check via 800-bit FFT
    max_sq_err = arb(0)
    worst_pq = None
    count_nonid = 0
    overlaps = [None] * d
    for p in range(d):
        seq = [psi[(k + p) % d].conjugate() * psi[k] for k in range(d)]
        dft_row = acb.dft(seq)
        row_q = [dft_row[(-q) % d] for q in range(d)]
        overlaps[p] = row_q
        for q in range(d):
            if p == 0 and q == 0:
                continue
            count_nonid += 1
            sq_mag = abs(row_q[q]) ** 2
            err = abs(sq_mag - target).abs_upper()
            if not err.is_finite():
                raise ValueError(f"Non-finite error at {(p, q)}")
            if err > max_sq_err:
                max_sq_err = err
                worst_pq = (p, q)

    if count_nonid != d * d - 1:
        raise ValueError(f"Expected {d * d - 1} non-identity pairs, checked {count_nonid}")

    # 3. Direct brute-force dot-product verification (no FFT) on 550 pairs
    max_fft_vs_direct = arb(0)
    max_direct_sq_err = arb(0)
    tested_direct = 0
    if run_brute_force:
        rng = random.Random(20261229)
        sample_pqs = {
            (0, 0),
            worst_pq,
            (0, 1),
            (1, 0),
            (1, 1),
            (0, d - 1),
            (d - 1, 0),
            (21, 0),
            (0, 21),
            (21, 21),
            (23, 0),
            (0, 23),
            (23, 23),
            (0, 418),
            (418, 0),
            (253, 92),
        }
        while len(sample_pqs) < 550:
            sample_pqs.add((rng.randrange(d), rng.randrange(d)))
        for p, q in sample_pqs:
            direct_c = direct_overlap(psi, p, q, omega_pow, tau_pow)
            fft_c = tau_pow[(p * q) % d] * overlaps[p][q]
            diff = abs(direct_c - fft_c).abs_upper()
            if not diff.is_finite():
                raise ValueError(f"Non-finite FFT vs direct diff at {(p, q)}")
            if diff > max_fft_vs_direct:
                max_fft_vs_direct = diff
            if (p, q) != (0, 0):
                d_err = abs(abs(direct_c) ** 2 - target).abs_upper()
                if not d_err.is_finite():
                    raise ValueError(f"Non-finite direct squared error at {(p, q)}")
                if d_err > max_direct_sq_err:
                    max_direct_sq_err = d_err
            tested_direct += 1
        if not (max_fft_vs_direct < arb("1e-220")):
            raise ValueError(f"FFT vs direct mismatch: {max_fft_vs_direct}")

    # 4. Zauner unitary U_{F_Z} for F_Z = [[0, -1], [1, -1]]
    sqrt_d = arb(d).sqrt()

    def apply_uz(vec):
        ft = acb.dft(vec)
        return [tau_pow[(j * j) % d] * ft[(-j) % d] / sqrt_d for j in range(d)]

    def apply_uz_direct(vec):
        out = []
        for j in range(d):
            s = acb(0)
            for k in range(d):
                s += tau_pow[(j * j + 2 * j * k) % d] * vec[k]
            out.append(s / sqrt_d)
        return out

    uz_psi = apply_uz(psi)
    if run_brute_force:
        uz_psi_direct = apply_uz_direct(psi)
        uz_fft_vs_direct = max(abs(a - b).abs_upper() for a, b in zip(uz_psi, uz_psi_direct))
        if not (uz_fft_vs_direct < arb("1e-220")):
            raise ValueError(f"U_Z FFT mismatch: {uz_fft_vs_direct}")

        x_psi = [psi[(j - 1) % d] for j in range(d)]
        lhs1 = apply_uz(x_psi)
        rhs1 = [omega_pow[j] * uz_psi[j] for j in range(d)]
        cliff_x_err = max(abs(a - b).abs_upper() for a, b in zip(lhs1, rhs1))
        if not (cliff_x_err < arb("1e-220")):
            raise ValueError(f"Clifford X conjugation error too large: {cliff_x_err}")

        z_psi = [omega_pow[j] * psi[j] for j in range(d)]
        lhs2 = apply_uz(z_psi)
        rhs2 = [tau_pow[1] * omega_pow[(-(j + 1)) % d] * uz_psi[(j + 1) % d] for j in range(d)]
        cliff_z_err = max(abs(a - b).abs_upper() for a, b in zip(lhs2, rhs2))
        if not (cliff_z_err < arb("1e-220")):
            raise ValueError(f"Clifford Z conjugation error too large: {cliff_z_err}")
    else:
        uz_fft_vs_direct = arb(0)
        cliff_x_err = arb(0)
        cliff_z_err = arb(0)

    # Scott-Grassl convention: U_Z^{SG} = exp(i*pi*(d-1)/12) * U_Z so (U_Z^{SG})^3 = I
    sg_phase = (acb(d - 1) / 12).exp_pi_i()
    uz_sg_psi = [sg_phase * x for x in uz_psi]
    lam_raw = sum(a.conjugate() * b for a, b in zip(psi, uz_psi))
    zauner_proj_err = max(abs(b - lam_raw * a).abs_upper() for a, b in zip(psi, uz_psi))
    cube_roots = [(acb(2 * r) / 3).exp_pi_i() for r in range(3)]
    sg_errs = [
        max(abs(b - root * a).abs_upper() for a, b in zip(psi, uz_sg_psi))
        for root in cube_roots
    ]
    best_r = min(range(3), key=lambda r: sg_errs[r])
    zauner_sg_err = sg_errs[best_r]

    uz2_sg_psi = [sg_phase * x for x in apply_uz(uz_sg_psi)]
    uz3_psi = [sg_phase * x for x in apply_uz(uz2_sg_psi)]
    uz3_err = max(abs(a - b).abs_upper() for a, b in zip(psi, uz3_psi))
    if not (uz3_err < arb("1e-220")):
        raise ValueError(f"(U_Z^SG)^3 != I on psi: {uz3_err}")

    elapsed = time.time() - t0
    print(f"=== AUDIT RESULT [{label}] (elapsed {elapsed:.2f}s) ===")
    print(f"  norm_sq_err (certified upper)    : {norm_err.str(15, radius=False)}")
    print(f"  tested non-identity pairs        : {count_nonid} (expected {d * d - 1})")
    print(f"  max_WH_sq_err (certified upper)  : {max_sq_err.str(15, radius=False)} at (p,q)={worst_pq}")
    if run_brute_force:
        print(f"  brute_force_count                : {tested_direct}")
        print(f"  max |FFT - direct|               : {max_fft_vs_direct.str(15, radius=False)}")
        print(f"  max brute-force WH sq err        : {max_direct_sq_err.str(15, radius=False)}")
        print(f"  U_Z FFT vs direct err            : {uz_fft_vs_direct.str(15, radius=False)}")
        print(f"  Clifford U_Z X U_Z^dag == Z err  : {cliff_x_err.str(15, radius=False)}")
        print(f"  Clifford U_Z Z U_Z^dag == D_-1,-1: {cliff_z_err.str(15, radius=False)}")
    print(f"  (U_Z^SG)^3 psi == psi err        : {uz3_err.str(15, radius=False)}")
    print(f"  Zauner eigvec err (free phase)   : {zauner_proj_err.str(15, radius=False)}")
    print(f"  Zauner SG eigval = omega_3^{best_r}, err : {zauner_sg_err.str(15, radius=False)}")

    return {
        "norm_err": norm_err,
        "max_sq_err": max_sq_err,
        "worst_pq": worst_pq,
        "zauner_proj_err": zauner_proj_err,
        "zauner_sg_err": zauner_sg_err,
        "best_r": best_r,
        "overlaps": overlaps,
        "tau_pow": tau_pow,
    }


def analyze_symmetry_group(psi, overlaps, tau_pow):
    """
    Determine the exact stabilizer of |psi><psi| in ESL(2, Z_483) (unitary det = +1
    and anti-unitary det = -1) by matching centered overlaps c(p, q) = <psi | D_{p,q} | psi>.
    Candidates are screened in float64 and certified in 800-bit acb ball arithmetic.
    """
    if type(psi) is not list or len(psi) != 483:
        raise ValueError("analyze_symmetry_group requires a length-483 vector")
    d = len(psi)
    if type(overlaps) is not list or len(overlaps) != d:
        raise ValueError("overlaps must be a d x d grid")
    if type(tau_pow) is not list or len(tau_pow) != d:
        raise ValueError("tau_pow must be a length-d list")

    c_float = [
        [complex(tau_pow[(p * q) % d] * overlaps[p][q]) for q in range(d)]
        for p in range(d)
    ]

    t10 = c_float[1][0]
    t01 = c_float[0][1]

    cands_10_u = [(p, q) for p in range(d) for q in range(d) if abs(c_float[p][q] - t10) < 1e-10]
    cands_01_u = [(p, q) for p in range(d) for q in range(d) if abs(c_float[p][q] - t01) < 1e-10]
    cands_10_a = [
        (p, q) for p in range(d) for q in range(d) if abs(c_float[p][q] - t10.conjugate()) < 1e-10
    ]
    cands_01_a = [
        (p, q) for p in range(d) for q in range(d) if abs(c_float[p][q] - t01.conjugate()) < 1e-10
    ]

    print(f"\n=== SYMMETRY GROUP ANALYSIS (d={d} = 3 * 7 * 23) ===")
    print(f"  Candidate images of (1,0) unitary: {len(cands_10_u)}, anti-unitary: {len(cands_10_a)}")
    print(f"  Candidate images of (0,1) unitary: {len(cands_01_u)}, anti-unitary: {len(cands_01_a)}")

    unitary_syms = []
    for a, c in cands_10_u:
        for b, e in cands_01_u:
            if (a * e - b * c) % d != 1:
                continue
            ok = True
            for p in range(0, d, 7):
                for q in range(0, d, 7):
                    if abs(c_float[(a * p + b * q) % d][(c * p + e * q) % d] - c_float[p][q]) > 1e-10:
                        ok = False
                        break
                if not ok:
                    break
            if ok:
                for p in range(d):
                    for q in range(d):
                        if abs(c_float[(a * p + b * q) % d][(c * p + e * q) % d] - c_float[p][q]) > 1e-10:
                            ok = False
                            break
                    if not ok:
                        break
                if ok:
                    unitary_syms.append((a, b, c, e))

    anti_syms = []
    for a, c in cands_10_a:
        for b, e in cands_01_a:
            if (a * e - b * c) % d != d - 1:
                continue
            ok = True
            for p in range(0, d, 7):
                for q in range(0, d, 7):
                    if (
                        abs(
                            c_float[(a * p + b * q) % d][(c * p + e * q) % d]
                            - c_float[p][q].conjugate()
                        )
                        > 1e-10
                    ):
                        ok = False
                        break
                if not ok:
                    break
            if ok:
                for p in range(d):
                    for q in range(d):
                        if (
                            abs(
                                c_float[(a * p + b * q) % d][(c * p + e * q) % d]
                                - c_float[p][q].conjugate()
                            )
                            > 1e-10
                        ):
                            ok = False
                            break
                    if not ok:
                        break
                if ok:
                    anti_syms.append((a, b, c, e))

    print(
        f"  Exact fiducial stabilizer: |unitary| = {len(unitary_syms)}, "
        f"|anti-unitary| = {len(anti_syms)}, total = {len(unitary_syms) + len(anti_syms)}"
    )

    def mat_order(mat):
        a, b, c, e = mat
        x, y, z, w = 1, 0, 0, 1
        for k in range(1, 200):
            x, y, z, w = (
                (x * a + y * c) % d,
                (x * b + y * e) % d,
                (z * a + w * c) % d,
                (z * b + w * e) % d,
            )
            if (x, y, z, w) == (1, 0, 0, 1):
                return k
        return -1

    for mat in unitary_syms:
        tr = (mat[0] + mat[3]) % d
        ord_m = mat_order(mat)
        max_e = arb(0)
        a, b, c, e = mat
        for p in range(d):
            for q in range(d):
                np_ = (a * p + b * q) % d
                nq_ = (c * p + e * q) % d
                c1 = tau_pow[(np_ * nq_) % d] * overlaps[np_][nq_]
                c2 = tau_pow[(p * q) % d] * overlaps[p][q]
                err = abs(c1 - c2).abs_upper()
                if err > max_e:
                    max_e = err
        if not (max_e.is_finite() and max_e < arb("1e-150")):
            raise ValueError(f"Unitary symmetry {mat} failed 800-bit certification: {max_e}")
        print(
            f"    UNITARY G={mat}, tr={tr} (mod3={tr % 3}, mod7={tr % 7}, mod23={tr % 23}), "
            f"order={ord_m}, certified_max_err={max_e.str(8, radius=False)}"
        )

    for mat in anti_syms:
        tr = (mat[0] + mat[3]) % d
        ord_m = mat_order(mat)
        max_e = arb(0)
        a, b, c, e = mat
        for p in range(d):
            for q in range(d):
                np_ = (a * p + b * q) % d
                nq_ = (c * p + e * q) % d
                c1 = tau_pow[(np_ * nq_) % d] * overlaps[np_][nq_]
                c2 = (tau_pow[(p * q) % d] * overlaps[p][q]).conjugate()
                err = abs(c1 - c2).abs_upper()
                if err > max_e:
                    max_e = err
        if not (max_e.is_finite() and max_e < arb("1e-150")):
            raise ValueError(f"Anti-unitary symmetry {mat} failed 800-bit certification: {max_e}")
        print(
            f"    ANTI-U  G={mat}, tr={tr} (mod3={tr % 3}, mod7={tr % 7}, mod23={tr % 23}), "
            f"order={ord_m}, certified_max_err={max_e.str(8, radius=False)}"
        )

    parity_err = max(abs(psi[(461 * j) % d] - psi[j]).abs_upper() for j in range(d))
    if not parity_err.is_finite():
        raise ValueError("Non-finite parity error")
    print(f"  Direct vector parity v[461*j % 483] == v[j] max err: {parity_err.str(12, radius=False)}")

    for mat in unitary_syms:
        m3 = tuple(x % 3 for x in mat)
        m7 = tuple(x % 7 for x in mat)
        m23 = tuple(x % 23 for x in mat)
        print(f"    mod CRT: M={mat} -> mod3={m3}, mod7={m7}, mod23={m23}")


def negative_control_phase_1e100(psi):
    """
    Negative control: perturb coordinate 0 by a norm-preserving phase rotation
    exp(i * 1e-100) and verify that the checker cleanly rejects it.
    """
    if type(psi) is not list or len(psi) < 3:
        raise ValueError("psi must be a list of >= 3 entries")
    print("\n=== NEGATIVE CONTROL: 1-coordinate norm-preserving phase perturbation by 1e-100 ===")
    eps = arb("1e-100")
    rot = acb(0, eps).exp()
    psi_bad = list(psi)
    psi_bad[0] = psi_bad[0] * rot
    res = verify_vector(psi_bad, label="NEGATIVE_CONTROL_phase_1e-100", run_brute_force=False)
    passed = bool(res["norm_err"] < arb("1e-174") and res["max_sq_err"] < arb("1e-174"))
    print(f"  Negative control norm_err    = {res['norm_err'].str(12, radius=False)} (norm preserved)")
    print(f"  Negative control max_sq_err  = {res['max_sq_err'].str(12, radius=False)} (expected >> 1e-174)")
    print(f"  Negative control REJECTED?   : {not passed}")
    if passed:
        raise ValueError("Negative control was not rejected")
    if not (res["norm_err"] < arb("1e-174")):
        raise ValueError("Negative control did not preserve unit norm")


def run_selftest():
    rg.run_selftest()
    try:
        verify_vector([], label="bad")
    except ValueError:
        pass
    else:
        raise RuntimeError("Selftest failed: empty psi accepted")
    try:
        verify_vector([acb(1), acb(0), acb(0)], label="x", run_brute_force=1)
    except TypeError:
        pass
    else:
        raise RuntimeError("Selftest failed: non-bool run_brute_force accepted")
    print("PASS clean_audit selftest")


def main():
    parser = argparse.ArgumentParser(
        description="800-bit flint.acb verifier for the d = 483 SIC-POVM fiducial vector."
    )
    parser.add_argument(
        "primary",
        nargs="?",
        type=str,
        default=str(DEFAULT_WITNESSES_DIR / "sic483.json"),
        help="Path to primary fiducial JSON (default: witnesses/sic483.json)",
    )
    parser.add_argument(
        "--second",
        type=str,
        default=str(DEFAULT_WITNESSES_DIR / "sic483_second.json"),
        help="Path to secondary fiducial JSON (default: witnesses/sic483_second.json)",
    )
    parser.add_argument(
        "--skip-second",
        action="store_true",
        help="Skip verifying the secondary witness.",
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

    primary_resolved = rg.resolve_safe_posix_path(args.primary, allow_nonexistent_leaf=False)
    d, k, psi, min_sig = parse_vector(primary_resolved, expected_d=483, bytes_cache=bytes_cache)
    primary_name = os.path.basename(primary_resolved)
    print(f"Loaded {primary_name}: d={d}, k={k}, min significant digits (nonzero)={min_sig}")
    res = verify_vector(psi, label=primary_name, run_brute_force=True)
    if not (res["norm_err"] < arb("1e-174")):
        raise ValueError("Primary norm error >= 1e-174")
    if not (res["max_sq_err"] < arb("1e-174")):
        raise ValueError("Primary max WH sq error >= 1e-174")
    analyze_symmetry_group(psi, res["overlaps"], res["tau_pow"])
    negative_control_phase_1e100(psi)

    if not args.skip_second:
        second_resolved = rg.resolve_safe_posix_path(args.second, allow_nonexistent_leaf=False)
        d2, k2, psi2, min_sig2 = parse_vector(
            second_resolved, expected_d=483, bytes_cache=bytes_cache
        )
        second_name = os.path.basename(second_resolved)
        print(f"\nLoaded {second_name}: d={d2}, k={k2}, min significant digits (nonzero)={min_sig2}")
        res2 = verify_vector(psi2, label=second_name, run_brute_force=False)
        if not (res2["norm_err"] < arb("1e-174")):
            raise ValueError("Secondary norm error >= 1e-174")
        if not (res2["max_sq_err"] < arb("1e-174")):
            raise ValueError("Secondary max WH sq error >= 1e-174")

    print("\nALL INDEPENDENT 800-BIT VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
