#!/usr/bin/env python3
"""
Generate figures/diagnostic.png directly from witnesses/sic483.json.
Computes all 233,288 non-identity Weyl-Heisenberg squared-overlap errors,
the 440 tower-subgroup overlaps on 23 Z_21^2, the 1e-100 phase-shift
negative control, and the CRT probability profile in 800-bit flint.acb
arithmetic, then renders a compact publication-grade diagnostic figure.

Dependencies: python-flint, numpy, matplotlib (and pillow for PNG optimization).
"""
import sys

sys.dont_write_bytecode = True

import argparse
import hashlib
import io
import os
from math import lcm
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_VERIF_DIR = str(ROOT / "verification")
if _VERIF_DIR not in sys.path:
    sys.path.insert(0, _VERIF_DIR)

import release_guard as rg

WITNESS_PATH = ROOT / "witnesses" / "sic483.json"
OUT_PATH = Path(__file__).resolve().parent / "diagnostic.png"
MAX_COMMON_DENOM_DIGITS = 500


def _validate_nonneg_real_1d(vals, name, *, expected_len=None):
    import numpy as np

    if isinstance(vals, np.ndarray):
        if vals.ndim != 1:
            raise ValueError(f"{name} must be 1-dimensional")
        if vals.dtype == np.bool_ or vals.dtype.kind not in ("i", "u", "f"):
            raise TypeError(f"{name} must contain real numeric values, not {vals.dtype}")
        seq = vals.tolist()
    elif type(vals) in (list, tuple):
        seq = vals
    else:
        raise TypeError(f"{name} must be a list, tuple, or 1D numpy array")
    if expected_len is not None:
        if len(seq) != expected_len:
            raise ValueError(f"{name} must have length {expected_len}, got {len(seq)}")
    elif len(seq) == 0:
        raise ValueError(f"{name} must be non-empty")
    for idx, elem in enumerate(seq):
        rg.require_finite_real(elem, f"{name}[{idx}]", lo=0.0)


def _validate_nonneg_real_2d(vals, name, *, expected_shape):
    import numpy as np

    rows_exp, cols_exp = expected_shape
    if isinstance(vals, np.ndarray):
        if vals.ndim != 2 or vals.shape != expected_shape:
            raise ValueError(f"{name} must have shape {expected_shape}, got {vals.shape}")
        if vals.dtype == np.bool_ or vals.dtype.kind not in ("i", "u", "f"):
            raise TypeError(f"{name} must contain real numeric values, not {vals.dtype}")
        mat = vals.tolist()
    elif type(vals) in (list, tuple):
        if len(vals) != rows_exp:
            raise ValueError(f"{name} must have {rows_exp} rows, got {len(vals)}")
        mat = vals
    else:
        raise TypeError(f"{name} must be a 2D list, tuple, or numpy array")
    for r_idx, row in enumerate(mat):
        if type(row) not in (list, tuple) or len(row) != cols_exp:
            raise ValueError(f"{name}[{r_idx}] must have length {cols_exp}")
        for c_idx, elem in enumerate(row):
            rg.require_finite_real(elem, f"{name}[{r_idx}][{c_idx}]", lo=0.0)


def _validate_metrics_dict(m):
    if type(m) is not dict:
        raise TypeError("metrics must be an exact dict")
    required_reals = (
        "norm_err",
        "worst_err",
        "zauner_err",
        "int_bound",
        "neg_worst",
    )
    for key in required_reals:
        if key not in m:
            raise ValueError(f"metrics missing key: {key}")
        rg.require_finite_real(m[key], f"metrics[{key!r}]", lo=0.0)
    worst_pq = m.get("worst_pq")
    if type(worst_pq) is not tuple or len(worst_pq) != 2:
        raise TypeError("metrics['worst_pq'] must be a 2-tuple of exact ints")
    rg.require_exact_int(worst_pq[0], "worst_pq[0]", lo=0, hi=482)
    rg.require_exact_int(worst_pq[1], "worst_pq[1]", lo=0, hi=482)
    if "tower_errs" not in m:
        raise ValueError("metrics missing key: tower_errs")
    _validate_nonneg_real_1d(m["tower_errs"], "metrics['tower_errs']")
    if "row_max" not in m:
        raise ValueError("metrics missing key: row_max")
    _validate_nonneg_real_1d(m["row_max"], "metrics['row_max']", expected_len=483)
    if "crt_prob" not in m:
        raise ValueError("metrics missing key: crt_prob")
    _validate_nonneg_real_2d(m["crt_prob"], "metrics['crt_prob']", expected_shape=(23, 21))
    return m


def compute_metrics(witness_path=WITNESS_PATH, *, bytes_cache=None):
    import numpy as np
    from flint import acb, arb, ctx, fmpz_mat

    ctx.prec = 800
    d, _k, pairs, _min_sig = rg.load_witness_json(
        witness_path, expected_d=483, bytes_cache=bytes_cache
    )
    psi = [acb(arb(r), arb(im)) for r, im in pairs]
    target = arb(1) / (d + 1)

    norm_err_arb = abs(sum(abs(z) ** 2 for z in psi) - 1).abs_upper()
    if not (norm_err_arb.is_finite() and norm_err_arb < arb("1e-174")):
        raise ValueError(f"Unit norm residual failed gate: {norm_err_arb}")
    norm_err = rg.require_finite_real(float(norm_err_arb), "norm_err", lo=0.0)

    omega_pow = [(acb(2 * m) / d).exp_pi_i() for m in range(d)]
    inv2 = (d + 1) // 2
    tau_exact = -(acb(1) / d).exp_pi_i()
    if not (abs(tau_exact - omega_pow[inv2]).abs_upper() < arb("1e-220")):
        raise ValueError("tau != omega^((d+1)/2) beyond 1e-220 tolerance")
    tau_pow = [omega_pow[(m * inv2) % d] for m in range(d)]

    # Row-wise max squared-overlap error across all 233,288 non-identity pairs
    row_max = np.zeros(d, dtype=float)
    overlaps = [None] * d
    worst_err_arb = arb(0)
    worst_pq = (0, 0)
    count_nonid = 0
    for p in range(d):
        seq = [psi[(k + p) % d].conjugate() * psi[k] for k in range(d)]
        dft_row = acb.dft(seq)
        row_q = [dft_row[(-q) % d] for q in range(d)]
        overlaps[p] = row_q
        rmax_arb = arb(0)
        for q in range(d):
            if p == 0 and q == 0:
                continue
            count_nonid += 1
            err_arb = abs(abs(row_q[q]) ** 2 - target).abs_upper()
            if not err_arb.is_finite():
                raise ValueError(f"Non-finite WH overlap error at {(p, q)}")
            if err_arb > rmax_arb:
                rmax_arb = err_arb
            if err_arb > worst_err_arb:
                worst_err_arb = err_arb
                worst_pq = (p, q)
        row_max[p] = rg.require_finite_real(float(rmax_arb), f"row_max[{p}]", lo=0.0)
    if count_nonid != d * d - 1:
        raise ValueError(f"Expected {d * d - 1} non-identity pairs, checked {count_nonid}")
    if not (worst_err_arb.is_finite() and worst_err_arb < arb("1e-174")):
        raise ValueError(f"Max WH squared-overlap error failed gate: {worst_err_arb}")
    worst_err = rg.require_finite_real(float(worst_err_arb), "worst_err", lo=0.0)

    # Zauner eigenvector error (Scott-Grassl convention)
    sqrt_d = arb(d).sqrt()
    ft = acb.dft(psi)
    sg_phase = (acb(d - 1) / 12).exp_pi_i()
    uz_sg = [sg_phase * tau_pow[(j * j) % d] * ft[(-j) % d] / sqrt_d for j in range(d)]
    zauner_err_arb = max(abs(b - a).abs_upper() for a, b in zip(psi, uz_sg))
    if not (zauner_err_arb.is_finite() and zauner_err_arb < arb("1e-174")):
        raise ValueError(f"Zauner eigenvector residual failed gate: {zauner_err_arb}")
    zauner_err = rg.require_finite_real(float(zauner_err_arb), "zauner_err", lo=0.0)

    # 440 nontrivial overlaps on 23 Z_21^2 compared to +1/22
    tower_errs_list = []
    target_22 = acb(1) / 22
    for i in range(21):
        for j in range(21):
            if i == 0 and j == 0:
                continue
            p, q = (23 * i) % d, (23 * j) % d
            c = tau_pow[(p * q) % d] * overlaps[p][q]
            t_err_arb = abs(c - target_22).abs_upper()
            if not (t_err_arb.is_finite() and t_err_arb < arb("1e-174")):
                raise ValueError(f"Tower overlap failed gate at ({i}, {j}): {t_err_arb}")
            tower_errs_list.append(
                rg.require_finite_real(float(t_err_arb), "tower_err", lo=0.0)
            )
    if len(tower_errs_list) != 440:
        raise ValueError(f"Expected 440 tower overlaps, got {len(tower_errs_list)}")
    tower_errs = np.array(tower_errs_list, dtype=float)

    # Negative control: 1-coordinate norm-preserving phase shift by 1e-100
    rot = acb(0, arb("1e-100")).exp()
    psi_bad = list(psi)
    psi_bad[0] = psi_bad[0] * rot
    neg_norm_err = abs(sum(abs(z) ** 2 for z in psi_bad) - 1).abs_upper()
    if not (neg_norm_err.is_finite() and neg_norm_err < arb("1e-174")):
        raise ValueError("Negative control did not preserve unit norm")
    neg_worst_arb = arb(0)
    for p in range(d):
        seq = [psi_bad[(k + p) % d].conjugate() * psi_bad[k] for k in range(d)]
        dft_row = acb.dft(seq)
        for q in range(d):
            if p == 0 and q == 0:
                continue
            err_arb = abs(abs(dft_row[(-q) % d]) ** 2 - target).abs_upper()
            if not err_arb.is_finite():
                raise ValueError(f"Non-finite negative control error at {(p, q)}")
            if err_arb > neg_worst_arb:
                neg_worst_arb = err_arb
    if neg_worst_arb < arb("1e-174"):
        raise ValueError("Negative control failed to break the 1e-174 verification gate")
    neg_worst = rg.require_finite_real(float(neg_worst_arb), "neg_worst", lo=0.0)

    # Exact pure-integer bound
    v_frac = [
        (
            rg.decimal_str_to_fraction(x, name=f"v[{i}].re"),
            rg.decimal_str_to_fraction(y, name=f"v[{i}].im"),
        )
        for i, (x, y) in enumerate(pairs)
    ]
    H = lcm(*(x.denominator for pair in v_frac for x in pair))
    rg.check_int_digit_bound(H, MAX_COMMON_DENOM_DIGITS, "H")
    z_int = [(int(H * x), int(H * y)) for x, y in v_frac]
    if not all(z_int[i] == z_int[(i * 461) % d] for i in range(d)):
        raise ValueError("Exact integer parity symmetry check failed")
    H2 = H * H
    H4 = H2 * H2
    int_norm = abs(sum(x * x + y * y for x, y in z_int) - H2)
    if not (10**150 * int_norm < H2):
        raise ValueError("Pure-integer norm residual exceeded threshold")

    h = d // 2 + 1
    A = fmpz_mat(h, d)
    B = fmpz_mat(h, d)
    for a in range(h):
        for j in range(d):
            x, y = z_int[j - a]
            u, w = z_int[(j + a) % d]
            A[a, j] = x * u - y * w
            B[a, j] = x * w + y * u
    R = A * A.transpose() + B * B.transpose()
    S = B * A.transpose()
    I = S - S.transpose()

    def idx(k):
        rg.require_exact_int(k, "k")
        r = (k * h) % d
        return min(r, d - r)

    denom = (d + 1) * H4
    worst_int = 0
    for p in range(d):
        total = 0
        for s in range(d):
            a_i, b_i = idx(p + s), idx(p - s)
            total += (
                abs((d + 1) * int(R[a_i, b_i]) - H4 * ((p == 0) + (s == 0)))
                + (d + 1) * abs(int(I[a_i, b_i]))
            )
        if total > worst_int:
            worst_int = total
    if not (10**150 * worst_int < denom):
        raise ValueError("Pure-integer WH squared-overlap bound exceeded threshold")
    int_bound = rg.require_finite_real(
        ((worst_int * 10**180 + denom - 1) // denom) * 1e-180,
        "int_bound",
        lo=0.0,
    )

    # CRT probability profile 23 x 21
    v_c = np.array([complex(float(r), float(im)) for r, im in pairs])
    if not np.all(np.isfinite(v_c.real)) or not np.all(np.isfinite(v_c.imag)):
        raise ValueError("Non-finite float coordinates in CRT profile")
    idx_arr = np.arange(d)
    crt_prob = np.zeros((23, 21), dtype=float)
    crt_prob[idx_arr % 23, idx_arr % 21] = d * np.abs(v_c) ** 2

    return _validate_metrics_dict(
        {
            "norm_err": norm_err,
            "worst_err": worst_err,
            "worst_pq": worst_pq,
            "zauner_err": zauner_err,
            "int_bound": int_bound,
            "tower_errs": tower_errs,
            "neg_worst": neg_worst,
            "row_max": row_max,
            "crt_prob": crt_prob,
        }
    )


def render_figure_bytes(m):
    _validate_metrics_dict(m)
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    ink = "#132a3e"
    muted = "#486073"
    teal = "#006d70"
    blue = "#2b5c99"
    slate = "#4f77aa"
    orange = "#c24914"
    grid = "#dce3e8"

    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.8,
            "text.color": ink,
            "axes.labelcolor": ink,
            "axes.edgecolor": grid,
            "xtick.color": ink,
            "ytick.color": ink,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.titleweight": "bold",
            "axes.titlepad": 9,
            "axes.titlesize": 10.2,
        }
    )

    fig, axs = plt.subplots(2, 2, figsize=(11.4, 7.0))
    fig.subplots_adjust(left=0.145, right=0.965, top=0.835, bottom=0.09, hspace=0.45, wspace=0.31)

    fig.text(
        0.035,
        0.945,
        "Weyl-Heisenberg SIC-POVM Verification in Dimension d = 483",
        fontsize=15.0,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.035,
        0.903,
        "175-digit fiducial (stabilizer C_6, aligned to 23e tower)  |  233,288 non-identity displacements  |  800-bit acb and exact integer bounds",
        fontsize=9.0,
        color=muted,
    )

    ax_a, ax_b, ax_c, ax_d = axs.flat

    # Panel A: Verification summary (-log10 of certified upper bounds)
    labels = [
        "Max WH error\n(233,288 pairs)",
        "23e tower +1/22\n(440 pairs)",
        "Unit norm error\n(800-bit acb)",
        "Zauner U_Z^SG\nresidual",
        "Pure-integer\nexact bound",
        "1e-100 shift\n(neg. control)",
    ]
    vals = [
        m["worst_err"],
        float(np.max(m["tower_errs"])),
        m["norm_err"],
        m["zauner_err"],
        m["int_bound"],
        m["neg_worst"],
    ]
    for v_idx, v in enumerate(vals):
        rg.require_finite_real(v, f"panel_a_val[{v_idx}]", lo=0.0)
        if v <= 0.0:
            raise ValueError(f"Non-positive metric value in Panel A at {v_idx}")
    digits = [-np.log10(v) for v in vals]
    colors = [teal, slate, teal, teal, blue, orange]
    y_pos = np.arange(len(labels))

    ax_a.grid(axis="x", color=grid, lw=0.6)
    ax_a.set_axisbelow(True)
    bars = ax_a.barh(y_pos, digits, height=0.60, color=colors, edgecolor="none")
    ax_a.invert_yaxis()
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(labels, fontsize=7.9)
    ax_a.set_xlim(0, 232)
    ax_a.set_xlabel("Certified precision (-log10 of upper bound)")
    ax_a.set_title("A  Certified Bounds and Negative Control", loc="left")
    ax_a.axvline(174.0, color=muted, ls="--", lw=0.9, alpha=0.8)
    ax_a.text(177.5, 5.15, "1e-174 gate", ha="left", va="center", fontsize=7.5, color=muted)

    annots = [
        f"{m['worst_err']:.2e}",
        f"{np.max(m['tower_errs']):.2e}",
        f"{m['norm_err']:.2e}",
        f"{m['zauner_err']:.2e}",
        f"<= {m['int_bound']:.2e}",
        f"{m['neg_worst']:.2e} (REJECT)",
    ]
    for bar, txt, col in zip(bars, annots, colors):
        w = bar.get_width()
        ax_a.text(
            w + 3.0,
            bar.get_y() + bar.get_height() / 2,
            txt,
            va="center",
            ha="left",
            fontsize=7.6,
            weight="bold" if col == orange else "normal",
            color=orange if col == orange else ink,
        )

    # Panel B: All 233,288 non-identity WH squared-overlap errors by shift p
    ax_b.grid(axis="y", color=grid, lw=0.6)
    ax_b.set_axisbelow(True)
    rows_scaled = m["row_max"] * 1e177
    ax_b.scatter(np.arange(483), rows_scaled, s=7, alpha=0.72, color=blue, lw=0)
    wp, wq = m["worst_pq"]
    ax_b.scatter([wp], [rows_scaled[wp]], s=34, color=orange, zorder=5)
    ax_b.annotate(
        f"Max {m['worst_err']:.2e} at ({wp}, {wq})",
        xy=(wp, rows_scaled[wp]),
        xytext=(92, 3.08),
        arrowprops=dict(arrowstyle="->", color=orange, lw=1.1),
        color=orange,
        fontsize=8.3,
        weight="bold",
    )
    ax_b.set_xlim(-10, 492)
    ax_b.set_ylim(0, 3.65)
    ax_b.set_xlabel("Weyl-Heisenberg shift p (0 to 482)")
    ax_b.set_ylabel("Max over q error (x 1e-177)")
    ax_b.set_title("B  WH Squared-Overlap Errors (233,288 Pairs)", loc="left")

    # Panel C: Fiducial probability profile in CRT coordinates (23 x 21)
    im = ax_c.imshow(
        m["crt_prob"],
        aspect="auto",
        origin="lower",
        cmap="viridis",
        interpolation="nearest",
    )
    ax_c.set_xlabel("Index modulo 21 (even parity: j <-> -j mod 21)")
    ax_c.set_ylabel("Index modulo 23")
    ax_c.set_xticks([0, 5, 10, 15, 20])
    ax_c.set_yticks([0, 5, 10, 15, 20, 22])
    ax_c.set_title("C  Fiducial Intensity in CRT Coords (Z_23 x Z_21)", loc="left")
    cb = fig.colorbar(im, ax=ax_c, pad=0.03, fraction=0.052)
    cb.set_label("483 * |psi_j|^2", fontsize=8.4)
    cb.ax.tick_params(labelsize=8.0)

    # Panel D: 23e tower alignment on 23 Z_21^2 (440 nontrivial overlaps at +1/22)
    ax_d.grid(axis="y", color=grid, lw=0.6)
    ax_d.set_axisbelow(True)
    t_scaled = m["tower_errs"] * 1e176
    x_idx = np.arange(1, len(t_scaled) + 1)
    ax_d.scatter(x_idx, t_scaled, s=8, alpha=0.72, color=teal, lw=0)
    t_max_idx = int(np.argmax(t_scaled))
    ax_d.scatter([x_idx[t_max_idx]], [t_scaled[t_max_idx]], s=30, color=orange, zorder=5)
    ax_d.axhline(float(np.max(t_scaled)), color=orange, ls=":", lw=0.9, alpha=0.8)
    ax_d.text(
        0.03,
        0.93,
        f"All 440 overlaps on 23 Z_21^2 equal +1/22\nmax |c - 1/22| = {np.max(m['tower_errs']):.2e} (scaled 22x: {22 * np.max(m['tower_errs']):.2e})",
        transform=ax_d.transAxes,
        va="top",
        ha="left",
        fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor=grid, alpha=0.95),
    )
    ax_d.set_xlim(-8, 449)
    ax_d.set_ylim(0, float(np.max(t_scaled)) * 1.40)
    ax_d.set_xlabel("Subgroup displacement index (1 to 440)")
    ax_d.set_ylabel("|<psi|D_(23i,23j)|psi> - 1/22| (x 1e-176)")
    ax_d.set_title("D  Aligned 23e Tower Overlaps on 23 Z_21^2", loc="left")

    raw_buf = io.BytesIO()
    fig.savefig(raw_buf, format="png", dpi=140, facecolor="white")
    plt.close(fig)
    png_bytes = raw_buf.getvalue()

    # Losslessly optimize PNG with Pillow (preserve full RGB for smooth colorbar; quantize only if > 148 KB)
    if not sys.flags.no_site:
        try:
            from PIL import Image
        except ImportError:
            Image = None
        if Image is not None:
            opt_buf = io.BytesIO()
            with Image.open(io.BytesIO(png_bytes)) as img:
                img.convert("RGB").save(opt_buf, format="PNG", optimize=True, compress_level=9)
            png_bytes = opt_buf.getvalue()
            if len(png_bytes) > 148_000:
                q_buf = io.BytesIO()
                with Image.open(io.BytesIO(png_bytes)) as img:
                    img_q = img.convert("RGB").quantize(
                        colors=256, method=Image.Quantize.FASTOCTREE
                    )
                    img_q.save(q_buf, format="PNG", optimize=True)
                png_bytes = q_buf.getvalue()

    if len(png_bytes) > rg.CANONICAL_PNG_MAX_BYTES:
        raise ValueError(
            f"Figure exceeds {rg.CANONICAL_PNG_MAX_BYTES} byte limit: {len(png_bytes)} bytes"
        )
    rg.validate_png_bytes(
        png_bytes,
        expected_size=rg.CANONICAL_PNG_SIZE,
        max_bytes=rg.CANONICAL_PNG_MAX_BYTES,
        use_pillow=True,
    )
    return png_bytes


def _same_dir_identity(dir_a, dir_b):
    st_a = os.lstat(dir_a)
    st_b = os.lstat(dir_b)
    return (st_a.st_dev, st_a.st_ino) == (st_b.st_dev, st_b.st_ino)


def _is_within_dir(child_dir, ancestor_dir):
    """Check directory containment by (st_dev, st_ino) to defeat APFS case/Unicode aliases."""
    anc_st = os.lstat(ancestor_dir)
    anc_id = (anc_st.st_dev, anc_st.st_ino)
    cur = Path(child_dir)
    while True:
        try:
            cur_st = os.lstat(cur)
        except FileNotFoundError:
            cur_st = None
        if cur_st is not None and (cur_st.st_dev, cur_st.st_ino) == anc_id:
            return True
        if cur == cur.parent:
            return False
        cur = cur.parent


def _is_canonical_target(target_dir_resolved, target_name, canonical_path_resolved):
    rg.require_exact_str(target_dir_resolved, "target_dir_resolved", non_empty=True)
    rg.require_exact_str(target_name, "target_name", non_empty=True)
    rg.require_exact_str(canonical_path_resolved, "canonical_path_resolved", non_empty=True)
    canon_dir = os.path.dirname(canonical_path_resolved)
    canon_name = os.path.basename(canonical_path_resolved)
    if not _same_dir_identity(target_dir_resolved, canon_dir):
        return False
    return target_name == canon_name or rg._same_fs_alias(target_name, canon_name)


def enforce_output_containment(target_dir_resolved, target_name, canonical_path_resolved=None):
    """Restrict in-repository publication strictly to exact figures/diagnostic.png."""
    rg.require_exact_str(target_dir_resolved, "target_dir_resolved", non_empty=True)
    rg.require_exact_str(target_name, "target_name", non_empty=True)
    if not target_name.endswith(".png") or "/" in target_name or target_name in (".", ".."):
        raise ValueError(f"Output filename must be a clean .png leaf name: {target_name!r}")
    if canonical_path_resolved is None:
        canonical_path_resolved = rg.resolve_safe_posix_path(
            str(OUT_PATH), allow_nonexistent_leaf=True
        )
    else:
        rg.require_exact_str(
            canonical_path_resolved, "canonical_path_resolved", non_empty=True
        )
    canon_dir = os.path.dirname(canonical_path_resolved)
    canon_name = os.path.basename(canonical_path_resolved)
    repo_root = os.path.dirname(canon_dir)

    if _same_dir_identity(target_dir_resolved, canon_dir) and (
        target_name == canon_name or rg._same_fs_alias(target_name, canon_name)
    ):
        if target_name != canon_name:
            raise ValueError(
                f"Refusing non-canonical alias {target_name!r} inside canonical figures directory"
            )
        return True

    if _is_within_dir(target_dir_resolved, repo_root):
        raise ValueError(
            "Refusing to write non-canonical output inside the repository; "
            "pass --output-dir DIR or -o PATH outside the repository."
        )

    dest_full = os.path.join(target_dir_resolved, target_name)
    try:
        dest_st = os.lstat(dest_full)
        canon_st = os.lstat(canonical_path_resolved)
    except FileNotFoundError:
        dest_st = None
        canon_st = None
    if (
        dest_st is not None
        and canon_st is not None
        and (dest_st.st_dev, dest_st.st_ino) == (canon_st.st_dev, canon_st.st_ino)
    ):
        raise ValueError("Refusing to overwrite hardlink to immutable canonical PNG")
    return False


def enforce_canonical_png_protection(
    target_dir_resolved, target_name, png_bytes, canonical_path_resolved=None
):
    rg.require_exact_str(target_dir_resolved, "target_dir_resolved", non_empty=True)
    rg.require_exact_str(target_name, "target_name", non_empty=True)
    rg.require_exact_bytes(png_bytes, "png_bytes", max_len=rg.MAX_PNG_BYTES)
    if canonical_path_resolved is None:
        canonical_path_resolved = rg.resolve_safe_posix_path(
            str(OUT_PATH), allow_nonexistent_leaf=True
        )
    else:
        rg.require_exact_str(
            canonical_path_resolved, "canonical_path_resolved", non_empty=True
        )
    is_canon = enforce_output_containment(
        target_dir_resolved, target_name, canonical_path_resolved
    )
    if is_canon:
        rendered_sha256 = hashlib.sha256(png_bytes).hexdigest()
        if rendered_sha256 != rg.PINNED_CANONICAL_PNG_SHA256:
            raise ValueError(
                "Rendered PNG bytes differ from the immutable canonical figures/diagnostic.png "
                f"(expected {rg.PINNED_CANONICAL_PNG_SHA256}, got {rendered_sha256}). "
                "Refusing to overwrite canonical PNG; pass --output-dir DIR or -o PATH outside the repository."
            )


def _resolve_output_target(output_dir=None, output_path=None):
    if output_dir is not None and output_path is not None:
        raise ValueError("--output-dir and -o/--output are mutually exclusive")
    if output_dir is not None:
        rg.require_exact_str(output_dir, "output_dir", non_empty=True)
        resolved_dir = rg.resolve_safe_posix_path(
            output_dir, allow_nonexistent_leaf=False, forbid_git=True
        )
        return resolved_dir, "diagnostic.png"
    if output_path is not None:
        rg.require_exact_str(output_path, "output_path", non_empty=True)
        resolved_out = rg.resolve_safe_posix_path(
            output_path, allow_nonexistent_leaf=True, forbid_git=True
        )
        parent_dir = os.path.dirname(resolved_out)
        leaf_name = os.path.basename(resolved_out)
        if not parent_dir or not leaf_name or leaf_name in (".", ".."):
            raise ValueError(f"Invalid output path: {output_path!r}")
        return parent_dir, leaf_name
    resolved_default = rg.resolve_safe_posix_path(
        str(OUT_PATH), allow_nonexistent_leaf=True, forbid_git=True
    )
    return os.path.dirname(resolved_default), os.path.basename(resolved_default)


def render_figure(m, *, output_dir=None, output_path=None):
    target_dir, target_name = _resolve_output_target(
        output_dir=output_dir, output_path=output_path
    )
    png_bytes = render_figure_bytes(m)
    enforce_canonical_png_protection(target_dir, target_name, png_bytes)
    rg.atomic_publish_files(target_dir, {target_name: png_bytes})
    full_out = f"{target_dir}/{target_name}"
    print(f"Wrote {full_out} ({len(png_bytes)} bytes)")
    return full_out, png_bytes


def run_selftest():
    rg.run_selftest()
    canon = rg.resolve_safe_posix_path(str(OUT_PATH), allow_nonexistent_leaf=True)
    canon_dir = os.path.dirname(canon)
    canon_name = os.path.basename(canon)
    try:
        enforce_canonical_png_protection(canon_dir, canon_name, b"not-canonical", canon)
    except ValueError as exc:
        if "--output-dir" not in str(exc) or "-o" not in str(exc):
            raise RuntimeError("Canonical protection message missing CLI guidance") from exc
    else:
        raise RuntimeError("Selftest failed: canonical PNG mismatch was not rejected")

    # External path outside repo with non-canonical bytes must be allowed
    enforce_canonical_png_protection("/private/tmp", "diagnostic.png", b"other-bytes", canon)

    # Metrics validation rejects bool, NaN, and Inf across scalars and arrays
    valid_metrics_template = {
        "norm_err": 1e-177,
        "worst_err": 1e-177,
        "worst_pq": (0, 65),
        "zauner_err": 1e-176,
        "int_bound": 1e-176,
        "neg_worst": 1e-103,
        "tower_errs": [1e-177, 2e-177],
        "row_max": [1e-177] * 483,
        "crt_prob": [[1.0] * 21 for _ in range(23)],
    }
    bad_metrics = dict(valid_metrics_template, norm_err=True)
    try:
        _validate_metrics_dict(bad_metrics)
    except TypeError:
        pass
    else:
        raise RuntimeError("Selftest failed: bool metric was accepted")

    bad_metrics = dict(valid_metrics_template, norm_err=float("nan"))
    try:
        _validate_metrics_dict(bad_metrics)
    except ValueError:
        pass
    else:
        raise RuntimeError("Selftest failed: NaN metric was accepted")

    bad_row = list(valid_metrics_template["row_max"])
    bad_row[0] = float("nan")
    try:
        _validate_metrics_dict(dict(valid_metrics_template, row_max=bad_row))
    except ValueError:
        pass
    else:
        raise RuntimeError("Selftest failed: NaN row_max was accepted")

    bad_crt = [list(r) for r in valid_metrics_template["crt_prob"]]
    bad_crt[0][0] = float("inf")
    try:
        _validate_metrics_dict(dict(valid_metrics_template, crt_prob=bad_crt))
    except ValueError:
        pass
    else:
        raise RuntimeError("Selftest failed: Inf crt_prob was accepted")

    # Validate canonical PNG on disk
    raw_png = rg.read_regular_file_bytes(str(OUT_PATH), max_bytes=rg.CANONICAL_PNG_MAX_BYTES)
    rg.validate_png_bytes(
        raw_png,
        expected_size=rg.CANONICAL_PNG_SIZE,
        max_bytes=rg.CANONICAL_PNG_MAX_BYTES,
        use_pillow=True,
    )
    print("PASS make_diagnostic selftest")


def main():
    parser = argparse.ArgumentParser(
        description="Verify and generate the d = 483 SIC-POVM diagnostic figure."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check-only",
        action="store_true",
        help="Verify release integrity, canonical PNG structure, and all mathematical bounds without writing.",
    )
    mode.add_argument(
        "--selftest",
        action="store_true",
        help="Run runtime validation, PNG parser, canonical protection, and atomic publisher self-tests.",
    )
    mode.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Existing directory in which to publish diagnostic.png atomically.",
    )
    mode.add_argument(
        "-o",
        "--output",
        type=str,
        default=None,
        help="Explicit output PNG path to publish atomically.",
    )
    args = parser.parse_args()

    if args.selftest:
        run_selftest()
        return

    if args.check_only:
        bytes_cache = rg.verify_release_integrity(
            ROOT, check_canonical_png=True, validate_png_structure=True, use_pillow=True
        )
        m = compute_metrics(WITNESS_PATH, bytes_cache=bytes_cache)
        print(
            f"PASS check-only: norm_err={m['norm_err']:.2e} "
            f"worst_err={m['worst_err']:.2e} at {m['worst_pq']} "
            f"int_bound={m['int_bound']:.2e} neg_worst={m['neg_worst']:.2e}"
        )
        return

    # Resolve and validate output containment up front before heavy computation
    target_dir, target_name = _resolve_output_target(
        output_dir=args.output_dir, output_path=args.output
    )
    enforce_output_containment(target_dir, target_name)

    # Bind generation to pinned release inputs (including canonical PNG pin) and full math verification
    bytes_cache = rg.verify_release_integrity(
        ROOT, check_canonical_png=True, validate_png_structure=True, use_pillow=True
    )
    m = compute_metrics(WITNESS_PATH, bytes_cache=bytes_cache)
    png_bytes = render_figure_bytes(m)
    enforce_canonical_png_protection(target_dir, target_name, png_bytes)
    rg.atomic_publish_files(target_dir, {target_name: png_bytes})
    print(f"Wrote {target_dir}/{target_name} ({len(png_bytes)} bytes)")


if __name__ == "__main__":
    main()
