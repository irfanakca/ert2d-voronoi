"""Supplementary figures of the reviewers' tests: S5 operator, S6 point spread, S7 random models, S8-S9 measured pseudosections.

    python scripts/review_figures.py --base RESULTS_V25 --out REVIEW_DIR [--which operator psf rand pseudo line]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import paper_field as fd
import paper_figures as pf
import numpy as np

KEY = {"voronoi": "voronoi", "triangle": "triangle", "rect": "rect"}


def despine(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#e3e7ed", lw=0.7)
    ax.set_axisbelow(True)


def fig_operator(base, out):
    plt = pf.setup()
    E = json.load(open(out / "operator.json"))["energy"]
    fig, ax = plt.subplots(1, 2, figsize=(7.5, 2.4), layout="constrained")
    for k in fd.KINDS:
        v = [r for r in E if r["kind"] == k]
        ax[0].plot([r["n_window"] for r in v], [100 * abs(r["wave"]) for r in v], color=pf.COL[k], marker=pf.MARK[k], ms=4.5, lw=1.5, label=pf.LAB[k])
        a = [0, 30, 60, 90, 120, 150]
        r = next(r for r in v if r["level"] == 4)
        ax[1].plot(a + [180], [100 * r[f"plane{q}"] for q in a] + [100 * r["plane0"]], color=pf.COL[k], marker=pf.MARK[k], ms=4.5, lw=1.5)
    n = np.array([400, 7000])
    ax[0].plot(n, 3 * n[0] / n, color=pf.FG2, lw=0.9, ls=(0, (4, 3)))
    ax[0].text(1500, 0.95, "1/n", color=pf.FG2, fontsize=8)
    ax[0].set_xscale("log"); ax[0].set_yscale("log")
    ax[0].set_xlabel("Number of cells in the window"); ax[0].set_ylabel("|Error| of the energy (%)")
    ax[1].set_xticks(range(0, 181, 30)); ax[1].set_xlabel("Direction of the gradient (°)"); ax[1].set_ylabel("Error of the energy (%)")
    ax[0].legend(fontsize=8, loc="lower left")
    for q, t in zip(ax, ("(a) Convergence for a smooth field", "(b) Dependence on direction")):
        despine(q); fd.panel_title(q, t)
    pf.save(fig, base, "Figure_S5"); plt.close(fig)


def fig_psf(base, out):
    plt = pf.setup()
    Z = np.load(out / "psf_maps.npz")
    xs, zs = Z["xs"], Z["zs"]
    names, depths = ("Voronoi", "Triangular", "Rect. (1/spacing)"), (0.75, 1.5, 2.5)
    fig, axes = plt.subplots(3, 3, figsize=(7.5, 3.9), layout="constrained", sharex=True, sharey=True)
    for c, n in enumerate(names):
        for r, d in enumerate(depths):
            ax, F = axes[r, c], Z[f"{n}|{d}"]
            im = ax.pcolormesh(xs, -zs, F / np.nanmax(F), cmap="RdBu_r", vmin=-1, vmax=1, shading="nearest", rasterized=True)
            ax.add_patch(plt.Rectangle((24.5, d - 0.35), 1.0, 0.7, fill=False, ec=pf.FG, lw=1.0))
            ax.set_xlim(19, 31); ax.set_ylim(6, 0)
            fd.panel_title(ax, f"({'abcdefghi'[3 * r + c]}) {n if r == 0 else ''}{', ' if r == 0 else ''}{d} m, max. {np.nanmax(F):.2f}")
            if c == 0:
                ax.set_ylabel("Depth (m)")
            if r == 2:
                ax.set_xlabel("Distance (m)")
    cb = fig.colorbar(im, ax=axes, shrink=0.6, pad=0.01); cb.set_label("Image / maximum"); cb.outline.set_visible(False)
    pf.save(fig, base, "Figure_S6"); plt.close(fig)


def fig_rand(base, out):
    plt = pf.setup()
    R = {(r["model"], r["mesh"]): r["err"] for r in json.load(open(out / "rows.json")) if r["group"] == "rand"}
    mo = sorted({m for m, _ in R})
    fig, axes = plt.subplots(1, 4, figsize=(7.5, 2.15), layout="constrained", sharex=True, sharey=True)
    v = np.array(list(R.values())); lim = (v.min() * 0.95, v.max() * 1.05)
    for ax, (a, b, t) in zip(axes, (("v", "t_eq", "(a) Triangular, equal"), ("v", "r1_eq", "(b) Rectangular, equal"), ("v", "t", "(c) Triangular, natural"), ("v", "r1", "(d) Rectangular, natural"))):
        x, y = np.array([R[m, b] for m in mo]), np.array([R[m, a] for m in mo])
        ax.plot(lim, lim, color=pf.LINE, lw=0.9)
        ax.plot(x, y, ls="", marker="o", ms=3, mfc=pf.COL["triangle" if b[0] == "t" else "rect"], mec="white", mew=0.3)
        ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal"); despine(ax); fd.panel_title(ax, t)
        ax.set_xlabel("Error, reference")
    axes[0].set_ylabel("Error, Voronoi")
    pf.save(fig, base, "Figure_S7"); plt.close(fig)


def fig_pseudo(base, out):
    plt = pf.setup()
    for name, fname, nc in (("kelenderis", "Figure_S8", 4), ("patara", "Figure_S9", 4)):
        q = fd.SURVEYS[name]
        sv = {i: fd.survey(name, i) for i in q["lines"]}
        lo, hi = fd.limits(np.concatenate([s.rhoa for s in sv.values()]), (1, 99))
        nr = -(-len(sv) // nc)
        fig, axes = plt.subplots(nr, nc, figsize=(7.5, 0.98 * nr + 0.55), layout="constrained", sharex=True, sharey=True)
        for ax in axes.flat[len(sv):]:
            ax.set_visible(False)
        for k, (ax, (i, s)) in enumerate(zip(axes.flat, sv.items())):
            fd.pseudosection(ax, s, np.asarray(s.rhoa, float), lo, hi)
            for ln in ax.lines:
                ln.set_markersize(ln.get_markersize() * 0.55)
            ax.set_title(f"{'k' if name == 'kelenderis' else 'A6_'}{i:{'d' if name == 'kelenderis' else '02d'}}, y = {(i - 1) * q['dy']:g} m", loc="left", fontsize=7.5, color=pf.FG, pad=2.5)
            ax.tick_params(labelsize=7)
            if k % nc == 0:
                ax.set_ylabel("Pseudodepth (m)", fontsize=7)
        fig.get_layout_engine().set(rect=(0, 0, 0.925, 1))
        fig.supxlabel("Distance x (m)", fontsize=8.5, color=pf.FG2)
        fig.canvas.draw(); fig.set_layout_engine("none")
        h = min(2.4 / fig.get_figheight(), 0.7)
        pf.colorbar(fig.add_axes((0.935, 0.5 - h / 2, 0.014, h)), lo, hi)
        pf.save(fig, base, fname); plt.close(fig)


FIGS = {"operator": fig_operator, "psf": fig_psf, "rand": fig_rand, "pseudo": fig_pseudo, "line": lambda base, out: fd.fig_patara(base, 10)}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--which", nargs="+", choices=list(FIGS), default=list(FIGS))
    a = ap.parse_args()
    for w in a.which:
        FIGS[w](a.base, a.out)
