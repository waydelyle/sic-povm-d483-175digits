#!/usr/bin/env python3
"""
Generate figures/diagnostic.png directly from witnesses/sic483.json.
Computes all 233,288 non-identity Weyl-Heisenberg squared-overlap errors,
the 440 tower-subgroup overlaps on 23 Z_21^2, the 1e-100 phase-shift
negative control, and the CRT probability profile in 800-bit flint.acb
arithmetic, then renders a compact publication-grade diagnostic figure.

Dependencies: python-flint, numpy, matplotlib (and pillow for PNG optimization).
"""
import json
from fractions import Fraction
from math import lcm
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from flint import acb, arb, ctx, fmpz_mat

ctx.prec = 800

ROOT = Path(__file__).resolve().parent.parent
WITNESS_PATH = ROOT / "witnesses" / "sic483.json"
OUT_PATH = Path(__file__).resolve().parent / "diagnostic.png"


def compute_metrics():
    with open(WITNESS_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    d = data["d"]
    assert d == 483
    psi = [acb(arb(r), arb(im)) for r, im in data["v"]]
    target = arb(1) / (d + 1)

    norm_err = float(abs(sum(abs(z) ** 2 for z in psi) - 1).abs_upper())

    omega_pow = [(acb(2 * m) / d).exp_pi_i() for m in range(d)]
    inv2 = (d + 1) // 2
    tau_pow = [omega_pow[(m * inv2) % d] for m in range(d)]

    # Row-wise max squared-overlap error across all 233,288 non-identity pairs
    row_max = np.zeros(d, dtype=float)
    overlaps = [None] * d
    worst_err_arb = arb(0)
    worst_pq = (0, 0)
    for p in range(d):
        seq = [psi[(k + p) % d].conjugate() * psi[k] for k in range(d)]
        dft_row = acb.dft(seq)
        row_q = [dft_row[(-q) % d] for q in range(d)]
        overlaps[p] = row_q
        rmax_arb = arb(0)
        for q in range(d):
            if p == 0 and q == 0:
                continue
            err_arb = abs(abs(row_q[q]) ** 2 - target).abs_upper()
            if err_arb > rmax_arb:
                rmax_arb = err_arb
            if err_arb > worst_err_arb:
                worst_err_arb = err_arb
                worst_pq = (p, q)
        row_max[p] = float(rmax_arb)
    worst_err = float(worst_err_arb)

    # Zauner eigenvector error (Scott-Grassl convention)
    sqrt_d = arb(d).sqrt()
    ft = acb.dft(psi)
    sg_phase = (acb(d - 1) / 12).exp_pi_i()
    uz_sg = [sg_phase * tau_pow[(j * j) % d] * ft[(-j) % d] / sqrt_d for j in range(d)]
    zauner_err = float(max(abs(b - a).abs_upper() for a, b in zip(psi, uz_sg)))

    # 440 nontrivial overlaps on 23 Z_21^2 compared to +1/22
    tower_errs = []
    target_22 = acb(1) / 22
    for i in range(21):
        for j in range(21):
            if i == 0 and j == 0:
                continue
            p, q = (23 * i) % d, (23 * j) % d
            c = tau_pow[(p * q) % d] * overlaps[p][q]
            tower_errs.append(float(abs(c - target_22).abs_upper()))
    tower_errs = np.array(tower_errs, dtype=float)
    assert len(tower_errs) == 440

    # Negative control: 1-coordinate norm-preserving phase shift by 1e-100
    rot = acb(0, arb("1e-100")).exp()
    psi_bad = list(psi)
    psi_bad[0] = psi_bad[0] * rot
    neg_worst_arb = arb(0)
    for p in range(d):
        seq = [psi_bad[(k + p) % d].conjugate() * psi_bad[k] for k in range(d)]
        dft_row = acb.dft(seq)
        for q in range(d):
            if p == 0 and q == 0:
                continue
            err_arb = abs(abs(dft_row[(-q) % d]) ** 2 - target).abs_upper()
            if err_arb > neg_worst_arb:
                neg_worst_arb = err_arb
    neg_worst = float(neg_worst_arb)

    # Exact pure-integer bound
    v_frac = [(Fraction(x), Fraction(y)) for x, y in data["v"]]
    H = lcm(*(x.denominator for pair in v_frac for x in pair))
    z_int = [(int(H * x), int(H * y)) for x, y in v_frac]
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
        r = (k * h) % d
        return min(r, d - r)

    denom = (d + 1) * H**4
    worst_int = 0
    for p in range(d):
        total = 0
        for s in range(d):
            a_i, b_i = idx(p + s), idx(p - s)
            total += abs((d + 1) * int(R[a_i, b_i]) - H**4 * ((p == 0) + (s == 0))) + (d + 1) * abs(int(I[a_i, b_i]))
        if total > worst_int:
            worst_int = total
    int_bound = ((worst_int * 10**180 + denom - 1) // denom) * 1e-180

    # CRT probability profile 23 x 21
    v_c = np.array([complex(float(r), float(im)) for r, im in data["v"]])
    idx_arr = np.arange(d)
    crt_prob = np.zeros((23, 21), dtype=float)
    crt_prob[idx_arr % 23, idx_arr % 21] = d * np.abs(v_c) ** 2

    return {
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


def render_figure(m):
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

    fig.savefig(OUT_PATH, dpi=140, facecolor="white")
    plt.close(fig)

    # Losslessly optimize PNG with Pillow (preserve full RGB for smooth colorbar; quantize only if > 148 KB)
    try:
        from PIL import Image

        with Image.open(OUT_PATH) as img:
            img.convert("RGB").save(OUT_PATH, format="PNG", optimize=True, compress_level=9)
        if OUT_PATH.stat().st_size > 148_000:
            with Image.open(OUT_PATH) as img:
                img_q = img.convert("RGB").quantize(colors=256, method=Image.Quantize.FASTOCTREE)
                img_q.save(OUT_PATH, format="PNG", optimize=True)
    except ImportError:
        pass

    size = OUT_PATH.stat().st_size
    print(f"Wrote {OUT_PATH} ({size} bytes)")
    assert size <= 150_000, f"Figure exceeds 150 KB limit: {size} bytes"


if __name__ == "__main__":
    metrics = compute_metrics()
    render_figure(metrics)
