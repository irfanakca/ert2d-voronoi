"""Synthetic figures of the article (Figures 6-10, S1-S3) from the 2.5D-solver results.

Figures 7, 8, 10, S2 and S3 use the models stored by paper_tables.py (first noise realization).  Figures 6 and S1 (mesh
refinement) and 9 (local refinement) need their own inversions, made by ``run`` with the settings of paper_tables.py
(median data weights, geometric smoothing weights, at most 10 iterations, no bounds); an interrupted run continues.

    python scripts/paper_figures.py run  --base DIR [--workers 8]      DIR holds tables/ (from paper_tables.py)
    python scripts/paper_figures.py plot --base DIR [--which models emb prior checker converge adaptive]
"""
from __future__ import annotations

import argparse
import dataclasses
import os
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_tables as pt                                       # noqa: E402  (sets the ERT_* environment)
import model_suite as ms                                        # noqa: E402
import numpy as np                                              # noqa: E402

SEEDS = pt.SEEDS
ADAPT_MODELS = ("blob", "step")
KINDS = ("voronoi", "triangle", "rect")
COL = {"voronoi": "#2563eb", "triangle": "#e8590c", "rect": "#2f9e44"}
MARK = {"voronoi": "o", "triangle": "s", "rect": "v"}
LAB = {"voronoi": "Voronoi", "triangle": "Triangular", "rect": "Rectangular"}
TITLE = {"step": "steps and vertical contact", "basin": "inclined interfaces", "blob": "irregularly shaped bodies",
         "arch": "wall, chamber and pipe"}
SHORT = {"step": "Steps, vertical contact", "basin": "Inclined interfaces", "blob": "Irregular bodies", "arch": "Wall, chamber, pipe",
         "emb": "Embedded bodies"}


# ------------------------------------------------------------------------------------ inversions
def job_list():
    jobs = []
    for s in SEEDS:
        jobs += [("conv", m, k, lev, s) for m in pt.SUITE for lev in range(4) for k in KINDS]
        for m in ADAPT_MODELS:
            jobs += [("uni", m, k, i, s) for k in KINDS[:2] for i in range(5)]
            jobs += [("adapt", m, k, 0, s) for k in KINDS[:2]]
    return jobs


def job_file(base, job):
    return base / "refinement" / "jobs" / ("{}_{}_{}_{}_{}.pkl".format(*job))


def run_job(args):
    base, job = Path(args[0]), args[1]
    what, model, kind, i, seed = job
    import adaptive_refine as ar
    from synthetic_truth import add_noise
    from ert2d.inversion import invert
    from ert2d.inversion.regularization import fv_energy_laplacian
    from ert2d.mesh import build_param_mesh
    from ert2d.viz.sections import flatten_cell_polys
    spec, g = ms.SPECS[model](), pt.geometry(model)
    rhoa = pickle.load(open(base / "tables" / "prep" / f"{model}.pkl", "rb"))["rhoa"]
    sv = dataclasses.replace(g, rhoa=add_noise(rhoa, spec["noise"], np.random.default_rng(seed)))
    sv.__post_init__()

    def solve(pm):
        C = fv_energy_laplacian(pm.cell_polys, pm.seeds if kind == "voronoi" else None)
        t0 = time.perf_counter()
        res = invert(sv, pm, C=C, roughness_form="C", max_iter=pt.MAX_ITER, tol=0.0, target_rms=100.0 * spec["noise"], rho_bound_factor=np.inf)
        row = dict(what=what, model=model, kind=kind, step=i, seed=seed, n=ms.core_n(pm, sv), fwd_node=int(res.space.n), rms=float(res.misfit),
                   iters=len(res.history), t=time.perf_counter() - t0)
        row.update(ms.evaluate(spec, sv, pm, res.rho_cell))
        pv, ci = flatten_cell_polys(pm.cell_polys)
        return dict(row=row, poly_verts=pv, cell_idx=ci, rho_cell=np.asarray(res.rho_cell, float)), res

    def mesh(div, **kw):
        return build_param_mesh(sv, kind=kind, wing=3.0, h_grad=ar.GRAD, surface_h=sv.spacing / div, padding="prolong", smooth_iters=10, **kw)

    if what == "conv":
        recs = [solve(ms.build_level(sv, ms.LEVELS[i])[kind])[0]]
    elif what == "uni":
        recs = [solve(mesh(ar.UNIFORM_DIVS[i]))[0]]
    else:
        recs, extra = [], None
        for r in range(ar.ROUNDS + 1):
            pm = mesh(ar.BASE_DIV, **({} if extra is None else dict(extra_points=extra)))
            rec, res = solve(pm)
            rec["row"]["step"] = r
            recs.append(rec)
            if r < ar.ROUNDS:
                extra = ar.refine_points(pm, res.rho_cell, extra)
    f = job_file(base, job)
    tmp = f.with_suffix(".tmp")
    pickle.dump(recs, open(tmp, "wb"))
    os.replace(tmp, f)
    return [r["row"] for r in recs]


def run(base, workers, only):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    (base / "refinement" / "jobs").mkdir(parents=True, exist_ok=True)
    jobs = [j for j in job_list() if not only or only in "_".join(map(str, j))]
    todo = [j for j in jobs if not job_file(base, j).exists()]
    print(f"{len(jobs)} jobs, {len(todo)} to run", flush=True)
    t0, bad = time.time(), 0
    with ProcessPoolExecutor(workers) as ex:
        fut = {ex.submit(run_job, (str(base), j)): j for j in todo}
        for k, f in enumerate(as_completed(fut), 1):
            try:
                r = f.result()[-1]
                print(f"{k}/{len(todo)} {time.time() - t0:.0f}s {'_'.join(map(str, fut[f]))} n {r['n']} rms {r['rms']:.2f} it {r['iters']} err {r['err']:.4f} t {r['t']:.0f}s", flush=True)
            except Exception as e:                                              # noqa: BLE001
                bad += 1
                print(f"{k}/{len(todo)} FAILED {fut[f]}: {e!r}", flush=True)
    print(f"finished, {bad} failed, {time.time() - t0:.0f} s", flush=True)


# ------------------------------------------------------------------------------------ figures
# Look of the ELRIS2D web application: banded colours, segmented colour bar, thin grey axes, faint cell edges,
# small electrode marks above the surface.  Palettes copied from its colormaps.js.
PALETTES = {
    "classic": [(0, 0, 0, 140), (0.1, 0, 0, 255), (0.22, 0, 120, 255), (0.33, 0, 210, 255), (0.42, 0, 255, 170), (0.52, 40, 230, 40),
                (0.62, 170, 255, 0), (0.7, 255, 240, 0), (0.78, 255, 160, 0), (0.86, 255, 60, 0), (0.93, 200, 0, 30), (1, 130, 0, 130)],
    "spectral": [(0, 94, 79, 162), (0.1, 50, 136, 189), (0.2, 102, 194, 165), (0.3, 171, 221, 164), (0.4, 230, 245, 152), (0.5, 255, 255, 191),
                 (0.6, 254, 224, 139), (0.7, 253, 174, 97), (0.8, 244, 109, 67), (0.9, 213, 62, 79), (1, 158, 1, 66)],
    "earthimager": [(i / 15, *c) for i, c in enumerate([(0, 0, 255), (0, 51, 255), (0, 102, 255), (0, 153, 255), (0, 204, 255), (0, 255, 255), (0, 255, 153),
                    (0, 255, 51), (51, 255, 0), (153, 255, 0), (255, 255, 0), (255, 204, 0), (255, 153, 0), (255, 102, 0), (255, 51, 0), (255, 0, 0)])],
}
STYLE = dict(cmap="earthimager", figs="figs", bands=16)            # 16 bands: one per colour of the EarthImager scale
FG, FG2, LINE = "#1b2230", "#4b5567", "#aab3c0"


def table_model(base, model, mesh, variant="base", seed=SEEDS[0]):
    return pickle.load(open(pt.job_file(base / "tables", (model, mesh, variant, "geo", seed)), "rb"))


def setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["Segoe UI", "Arial", "DejaVu Sans"], "mathtext.fontset": "custom", "mathtext.rm": "Segoe UI", "mathtext.it": "Segoe UI:italic",
                         "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "savefig.dpi": 400,
                         "axes.edgecolor": LINE, "axes.linewidth": 0.7, "axes.labelcolor": FG2, "text.color": FG, "xtick.color": LINE, "ytick.color": LINE,
                         "xtick.labelcolor": FG2, "ytick.labelcolor": FG2, "xtick.major.size": 3, "ytick.major.size": 3, "xtick.major.width": 0.7,
                         "ytick.major.width": 0.7, "legend.frameon": False})
    return plt


class Sheet:
    """Section panels placed in inches, so that the gaps do not depend on the aspect of the sections."""

    def __init__(self, plt, sv, ncol, nrow, width=7.5, vex=1.0, hgap=0.52, vgap=0.34, left=0.45, right=0.60, top=0.24, bottom=0.42, bars=1, extra=0.0):
        ex = np.asarray(sv.electrode_x, float)
        self.w = (width - left - extra - right * bars - (ncol - 1) * hgap) / ncol
        self.h = self.w * vex * float(sv.z_max) / (ex.max() - ex.min())
        self.W, self.H = width, top + bottom + nrow * self.h + (nrow - 1) * vgap
        self.fig = plt.figure(figsize=(self.W, self.H))
        self.pos = lambda r, c: (left + c * (self.w + hgap + (right if bars > 1 else 0)), self.H - top - (r + 1) * self.h - r * vgap)

    def box(self, x, y, w, h):
        return self.fig.add_axes((x / self.W, y / self.H, w / self.W, h / self.H))

    def panel(self, r, c, xshift=0.0):
        x, y = self.pos(r, c)
        return self.box(x + xshift, y, self.w, self.h)

    def bar(self, r0, r1, c, lo, hi, xshift=0.0):
        x, y1 = self.pos(r0, c)
        y0 = self.pos(r1, c)[1]
        colorbar(self.box(x + xshift + self.w + 0.1, y0, 0.1, y1 + self.h - y0), lo, hi)


def cmap_norm(lo, hi):
    from matplotlib.colors import BoundaryNorm, ListedColormap
    s = np.array(PALETTES[STYLE["cmap"]], float)
    t = np.linspace(0, 1, STYLE["bands"])
    rgb = np.column_stack([np.interp(t, s[:, 0], s[:, k]) for k in (1, 2, 3)]) / 255
    return ListedColormap(rgb), BoundaryNorm(np.linspace(np.log10(lo), np.log10(hi), STYLE["bands"] + 1), STYLE["bands"])


def color(rho, lo, hi):
    cm, nm = cmap_norm(lo, hi)
    e = 1e-9
    return cm(nm(np.clip(np.log10(np.asarray(rho, float)), np.log10(lo) + e, np.log10(hi) - e)))


def number(v):
    return f"{v:.0f}" if v >= 20 else f"{v:.1f}".rstrip("0").rstrip(".")


def colorbar(ax, lo, hi):
    n = STYLE["bands"]
    v = np.linspace(np.log10(lo), np.log10(hi), n + 1)
    for i in range(n):
        ax.axhspan(i, i + 1, color=color(10 ** (0.5 * (v[i] + v[i + 1])), lo, hi), lw=0)
    height = ax.get_position().height * ax.figure.get_figheight()
    pos = lambda q: n * np.log10(q / lo) / np.log10(hi / lo)
    gap = 0.17 * n / height
    ticks = [lo, hi]                                                # the limits, then round values where there is room
    for group in ((1,), (2, 5), (3,)):
        for e in range(0, 6):
            for q in (g * 10.0 ** e for g in group):
                if lo < q < hi and min(abs(pos(q) - pos(k)) for k in ticks) >= gap:
                    ticks.append(q)
    ax.set_yticks([pos(q) for q in ticks], [number(q) for q in ticks])
    ax.yaxis.tick_right()
    ax.set_xticks([]); ax.set_xlim(0, 1); ax.set_ylim(0, n)
    ax.tick_params(labelsize=8, size=2)
    ax.set_title("Ω·m", loc="left", fontsize=8.5, color=FG2, pad=5)


def frame(ax, sv, title, ylabel=True, xlabel=False, xticks=True):
    ex, zm = np.asarray(sv.electrode_x, float), float(sv.z_max)
    ax.set_xlim(ex.min(), ex.max()); ax.set_ylim(zm, 0)
    ax.set_yticks([t for t in ((0, 2, 4, 6) if zm > 3.5 else (0, 1, 2, 3)) if t <= zm])
    sz = 2.6 if len(ex) > 45 else 3.0
    ax.plot(ex, np.full_like(ex, 0.0), ls="", marker=[(-0.5, 1.1), (0.5, 1.1), (0, 0.1)], ms=sz, mfc=FG, mec="none", clip_on=False, zorder=10)
    ax.set_title(title, loc="left", fontsize=9, fontweight=600, color=FG, pad=5)
    if ylabel:
        ax.set_ylabel("Depth (m)")
    if xlabel:
        ax.set_xlabel("Distance (m)")
    if not xticks:
        ax.set_xticklabels([])


def section(ax, rec, sv, lo, hi):
    from matplotlib.collections import PolyCollection
    from matplotlib.patches import Polygon
    from fair import footprint_polygon
    polys = [np.column_stack([p[:, 0], -p[:, 1]]) for p in rec["poly_verts"]]
    fp = np.asarray(footprint_polygon(sv), float)
    fp = np.column_stack([fp[:, 0], np.abs(fp[:, 1])])
    face = color(rec["rho_cell"][rec["cell_idx"]], lo, hi)
    seam = PolyCollection(polys, facecolors=face, edgecolors=face, linewidths=0.4)       # closes the hairlines between cells
    edge = PolyCollection(polys, facecolors="none", edgecolors=(0, 0, 0, 0.28), linewidths=0.25)
    for q in (seam, edge):
        ax.add_collection(q)
        q.set_clip_path(Polygon(fp, transform=ax.transData))


def outline(ax, x, z, **kw):
    import matplotlib.patheffects as pe
    ax.plot(x, np.abs(z), color=FG, lw=1.0, solid_joinstyle="miter", path_effects=[pe.Stroke(linewidth=2.2, foreground=(1, 1, 1, 0.75)), pe.Normal()], **kw)


def outlines(ax, spec, sv):
    """Boundaries inside the section (the frame itself is not drawn)."""
    from shapely.geometry import box
    from shapely.ops import linemerge, unary_union
    ex, zm = np.asarray(sv.electrode_x, float), float(sv.z_max)
    inner = box(ex.min() + 1e-6, -zm + 1e-6, ex.max() - 1e-6, -1e-6)
    pieces = ms.pieces_of(spec, ex.min(), ex.max(), -zm)
    ln = unary_union([g.boundary for _, _, g in pieces]).intersection(inner)
    ln = linemerge(ln) if ln.geom_type == "MultiLineString" else ln
    for q in getattr(ln, "geoms", [ln]):
        outline(ax, *np.asarray(q.coords).T)


def truth(ax, spec, sv, lo, hi):
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path as MPath
    ex, zm = np.asarray(sv.electrode_x, float), float(sv.z_max)
    for _, rho, g in ms.pieces_of(spec, ex.min(), ex.max(), -zm):
        for p in getattr(g, "geoms", [g]):
            rings = [np.asarray(r.coords) * (1, -1) for r in [p.exterior, *p.interiors]]
            path = MPath.make_compound_path(*[MPath(r, closed=True) for r in rings])
            c = color(rho, lo, hi)
            ax.add_patch(PathPatch(path, facecolor=c, edgecolor=c, lw=0.3))


def save(fig, base, fname):
    out = base / STYLE["figs"]
    out.mkdir(exist_ok=True)
    fig.savefig(out / f"{fname}.png")
    fig.savefig(out / f"{fname}.pdf")
    print(fname, flush=True)


LIMS = {"step": (30, 400), "basin": (100, 500), "blob": (15, 800), "arch": (15, 5000), "emb": (10, 10000)}


def error_bars(ax, base, model, title, first):
    """Recovery error (bars) and boundary error (dots) of all schemes at equal numbers of unknowns and at the natural settings."""
    import json
    R, T = json.load(open(base / "tables" / "rows.json")), json.load(open(base / "tables" / "times_alone.json"))
    schemes = (("v", "v", "Voronoi", "voronoi"), ("t_eq", "t", "Triangular", "triangle"), ("r1_eq", "r1", "Rect.,\n1/spacing", "rect"), ("r2_eq", "r2", "Rect.,\n2/spacing", "rect"))
    for i, (e, n, lab, kind) in enumerate(schemes):
        for j, mesh in enumerate((e, n)):
            v = [r for r in R if (r["model"], r["mesh"], r["variant"], r["weights"]) == (model, mesh, "base", "geo")]
            assert len(v) == 5
            q, s, b, u = (f([r[k] for r in v]) for f, k in ((np.mean, "err"), (lambda z: np.std(z, ddof=1), "err"), (np.mean, "err_edge"), (np.mean, "n")))
            x, sec = i + (j - 0.5) * 0.42, T[f"{model} {mesh}"][0]
            ax.bar(x, q, 0.38, color=COL[kind], alpha=(0.95, 0.5)[j], lw=0)
            ax.errorbar(x, q, yerr=s, color=FG, lw=0.8)
            ax.plot(x, b, marker="D", ms=3.2, mfc="white", mec=FG, mew=0.7, ls="")
            ax.text(x, 0.012, f"{u:.0f}, {sec:.0f} s", rotation=90, ha="center", va="bottom", fontsize=6.5, color=("white", FG)[j])
    ax.set_xticks(range(4), [q[2] for q in schemes], fontsize=7.5); ax.set_xlim(-0.55, 3.55); ax.set_ylim(0, None)
    ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#e3e7ed", lw=0.7); ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=9, fontweight=600, color=FG, pad=5)
    if first:
        ax.set_ylabel("Recovery error")


def fig_models(base):
    plt = setup()
    for models, fname in ((("step", "blob"), "Figure_7"), (("basin", "arch"), "Figure_S2")):
        letters = iter("abcdefgh")
        svs = [pt.geometry(m) for m in models]
        flat = max(svs, key=lambda q: float(q.z_max) / np.ptp(q.electrode_x))
        low, row, gap = 0.36, 1.35, 0.68                              # bar charts of Figure 7 below the sections
        S = Sheet(plt, flat, 2, 4, bars=2, hgap=0.34, right=0.56, **(dict(bottom=low + row + gap) if fname == "Figure_7" else {}))
        for c, (m, sv) in enumerate(zip(models, svs)):
            spec, (lo, hi) = ms.SPECS[m](), LIMS[m]
            ax = S.panel(0, c)
            truth(ax, spec, sv, lo, hi)
            frame(ax, sv, f"({next(letters)}) True model, {TITLE[m]}", ylabel=c == 0, xticks=False)
            for r, (kind, mesh) in enumerate((("voronoi", "v"), ("triangle", "t_eq"), ("rect", "r1_eq")), start=1):
                rec = table_model(base, m, mesh)
                ax = S.panel(r, c)
                section(ax, rec, sv, lo, hi)
                outlines(ax, spec, sv)
                frame(ax, sv, f"({next(letters)}) {LAB[kind]}, {rec['row']['n']} unknowns, RMS {rec['row']['rms']:.1f}%", ylabel=c == 0, xlabel=r == 3, xticks=r == 3)
            S.bar(0, 3, c, lo, hi)
            if fname == "Figure_7":
                x, _ = S.pos(3, c)
                error_bars(S.box(x, low, S.w + (0.45 if c else 0.45), row), base, m, f"({'ij'[c]}) Recovery error", c == 0)
        save(S.fig, base, fname)
        plt.close(S.fig)


def fig_emb(base):
    plt = setup()
    spec, sv, (lo, hi) = ms.SPECS["emb"](), pt.geometry("emb"), LIMS["emb"]
    S = Sheet(plt, sv, 2, 4, hgap=0.22, vgap=0.36)
    ax = S.panel(0, 0, xshift=0.5 * (S.w + 0.22))
    truth(ax, spec, sv, lo, hi)
    frame(ax, sv, "(a) True model", xticks=False)
    letters = iter("bcdefg")
    for r, (kind, meshes) in enumerate((("voronoi", ("v", "v_free")), ("triangle", ("t_eq", "t_free")), ("rect", ("r1_eq", "r1_free"))), start=1):
        for c, mesh in enumerate(meshes):
            rec = table_model(base, "emb", mesh)
            ax = S.panel(r, c)
            section(ax, rec, sv, lo, hi)
            outlines(ax, spec, sv)
            frame(ax, sv, f"({next(letters)}) {LAB[kind]}, {rec['row']['n']} unknowns ({('equal', 'free')[c]})", ylabel=c == 0, xlabel=r == 3, xticks=r == 3)
            if c == 1:
                ax.set_yticklabels([])
    S.bar(0, 3, 1, lo, hi)
    save(S.fig, base, "Figure_8")
    plt.close(S.fig)


def fig_prior(base, model="blob"):
    plt = setup()
    spec, sv, (lo, hi) = ms.SPECS[model](), pt.geometry(model), LIMS[model]
    S = Sheet(plt, sv, 2, 2, hgap=0.22)
    for k, (mesh, var, lab) in enumerate((("r1", "base", "Rectangular, no prior"), ("r1", "weights", "Rectangular, boundary weights"),
                                          ("v", "base", "Voronoi, no prior"), ("v", "aligned", "Voronoi, aligned cells and weights"))):
        r, c = divmod(k, 2)
        rec = table_model(base, model, mesh, var)
        ax = S.panel(r, c)
        section(ax, rec, sv, lo, hi)
        outlines(ax, spec, sv)
        frame(ax, sv, f"({'abcd'[k]}) {lab}, {rec['row']['n']} unknowns", ylabel=c == 0, xlabel=r == 1, xticks=r == 1)
        if c == 1:
            ax.set_yticklabels([])
    S.bar(0, 1, 1, lo, hi)
    save(S.fig, base, "Figure_10")
    plt.close(S.fig)


def fig_checker(base, vex=4.0, lo=25.0, hi=400.0):
    from matplotlib.patches import Rectangle
    plt = setup()
    sv, fn = pt.geometry("cb3"), pt.cb_rho("cb3")
    ex, zm = np.asarray(sv.electrode_x, float), float(sv.z_max)
    S = Sheet(plt, sv, 2, 2, vex=vex, hgap=0.22)
    ax = S.panel(0, 0)
    for x in np.arange(ex.min(), ex.max(), 6.0):
        for z0, z1 in ((0.0, 3.0), (3.0, zm)):
            ax.add_patch(Rectangle((x, z0), 6.0, z1 - z0, color=color(float(fn(np.array(x + 3.0), np.array(-0.5 * (z0 + z1)))), lo, hi), lw=0))
    frame(ax, sv, "(a) True model", xticks=False)
    for k, (mesh, kind) in enumerate(zip(("f_v", "f_t", "f_r"), KINDS), start=1):
        r, c = divmod(k, 2)
        rec = table_model(base, "cb3", mesh)
        ax = S.panel(r, c)
        section(ax, rec, sv, lo, hi)
        for x in np.arange(6.0, ex.max(), 6.0):
            ax.plot([x, x], [0, zm], color=FG, lw=0.6, alpha=0.7)
        ax.plot([ex.min(), ex.max()], [3, 3], color=FG, lw=0.6, alpha=0.7)
        frame(ax, sv, f"({'abcd'[k]}) {LAB[kind]}, {rec['row']['n']} unknowns", ylabel=c == 0, xlabel=r == 1, xticks=r == 1)
        if c == 1:
            ax.set_yticklabels([])
    S.bar(0, 1, 1, lo, hi)
    save(S.fig, base, "Figure_S3")
    plt.close(S.fig)


def refinement_rows(base):
    return [r["row"] for f in (base / "refinement" / "jobs").glob("*.pkl") for r in pickle.load(open(f, "rb"))]


def curve_axes(ax, ticks):
    from matplotlib.ticker import NullFormatter, ScalarFormatter
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(ScalarFormatter()); ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(ticks); ax.tick_params(which="minor", length=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e3e7ed", lw=0.7); ax.set_axisbelow(True)
    ax.set_xlabel("Number of unknowns")


def fig_converge(base):
    plt = setup()
    rows = [r for r in refinement_rows(base) if r["what"] == "conv"]
    for models, fname, shape, size in ((("step", "blob", "emb"), "Figure_6", (1, 3), (7.5, 2.5)), (pt.SUITE, "Figure_S1", (2, 3), (7.5, 4.7))):
        fig, axes = plt.subplots(*shape, figsize=size, layout="constrained", squeeze=False)
        for ax, m, q in zip(axes.ravel(), models, "abcde"):
            for kind in KINDS:
                g = [[r for r in rows if (r["model"], r["kind"], r["step"]) == (m, kind, lev)] for lev in range(4)]
                g = [s for s in g if s]
                ax.errorbar([np.mean([r["n"] for r in s]) for s in g], [np.mean([r["err"] for r in s]) for s in g],
                            yerr=[np.std([r["err"] for r in s], ddof=1) if len(s) > 1 else 0 for s in g], color=COL[kind], marker=MARK[kind], ms=5,
                            mec="white", mew=0.6, lw=1.6, elinewidth=0.9, capsize=0, label=LAB[kind])
            curve_axes(ax, [150, 300, 700, 1500] if m == "arch" else [300, 600, 1200, 2500])
            a, b = ax.get_ylim()
            ax.set_ylim(0.85 * 0.5 * (a + b), 1.15 * 0.5 * (a + b))            # the same relative range in every panel
            ax.set_title(f"({q}) {SHORT[m]}", loc="left", fontsize=9, fontweight=600)
        for ax in axes[:, 0]:
            ax.set_ylabel("Recovery error")
        h, lb = axes[0, 0].get_legend_handles_labels()
        if len(models) < axes.size:
            axes.ravel()[-1].axis("off"); axes.ravel()[-1].legend(h, lb, loc="center")
        else:
            axes[0, 0].legend(h, lb, fontsize=8)
        save(fig, base, fname)
        plt.close(fig)


def fig_adaptive(base, model="blob"):
    plt = setup()
    rows = [r for r in refinement_rows(base) if r["model"] == model]
    spec, sv, (lo, hi) = ms.SPECS[model](), pt.geometry(model), LIMS[model]
    recs = pickle.load(open(job_file(base, ("adapt", model, "voronoi", 0, SEEDS[0])), "rb"))
    side = 2.75
    S = Sheet(plt, sv, 1, 2, extra=side, vgap=0.42, bottom=0.45)
    for r, (rec, lab) in enumerate(((recs[0], "(a) Initial mesh"), (recs[-1], "(b) After three refinements"))):
        ax = S.panel(r, 0)
        section(ax, rec, sv, lo, hi)
        outlines(ax, spec, sv)
        frame(ax, sv, f"{lab}, {rec['row']['n']} unknowns", xlabel=r == 1, xticks=r == 1)
    S.bar(0, 1, 0, lo, hi)
    ax = S.box(S.W - side + 0.55, 0.42, side - 0.65, S.H - 0.42 - 0.24)
    for kind in KINDS[:2]:
        u = [(r["n"], r["err"]) for r in rows if r["what"] == "uni" and r["kind"] == kind]
        ax.scatter(*zip(*u), marker=MARK[kind], s=13, color=COL[kind], alpha=0.3, linewidths=0, label=f"{LAB[kind]}, uniform")
        a = [[r for r in rows if r["what"] == "adapt" and r["kind"] == kind and r["step"] == k] for k in range(4)]
        ax.plot([np.mean([r["n"] for r in s]) for s in a], [np.mean([r["err"] for r in s]) for s in a], MARK[kind] + "-", color=COL[kind], lw=1.6, ms=5,
                mec="white", mew=0.6, label=f"{LAB[kind]}, local (mean)")
    curve_axes(ax, [300, 600, 1500, 4000])
    ax.set_ylabel("Recovery error")
    ax.legend(fontsize=7, labelspacing=0.25)
    ax.set_title("(c) Recovery error", loc="left", fontsize=9, fontweight=600)
    save(S.fig, base, "Figure_9")
    plt.close(S.fig)


FIGS = {"models": fig_models, "emb": fig_emb, "prior": fig_prior, "checker": fig_checker, "converge": fig_converge, "adaptive": fig_adaptive}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["run", "plot"])
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", default="")
    ap.add_argument("--which", nargs="+", choices=list(FIGS), default=list(FIGS))
    ap.add_argument("--cmap", choices=list(PALETTES), default=STYLE["cmap"])
    ap.add_argument("--figs", default=STYLE["figs"], help="output folder below --base")
    a = ap.parse_args()
    STYLE.update(cmap=a.cmap, figs=a.figs)
    if a.what == "run":
        run(a.base, a.workers, a.only)
    else:
        for w in a.which:
            FIGS[w](a.base)


if __name__ == "__main__":
    main()
