"""Field examples of the article (Figures 11-13, Tables 4-5) with the 2.5D solver, in the style of paper_figures.py.

Meshes as before (dense_compare.build_all: Voronoi surface cells = spacing/4, triangular and rectangular meshes tuned to the
same number of unknowns).  Inversion settings of paper_tables.py: median data weights, geometric smoothing weights, at most 10
iterations, no bounds; target RMS 2%.  Every iteration is stored, so the stopping rule can be examined without a new run.

    python scripts/paper_field.py run    --base DIR [--workers 8] [--only TEXT]
    python scripts/paper_field.py tables --base DIR             -> DIR/field/tables.md
    python scripts/paper_field.py plot   --base DIR [--which profile maps misfit]
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_tables as pt                                       # noqa: E402  (sets the ERT_* environment)
import paper_figures as pf                                      # noqa: E402
import numpy as np                                              # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data"
SURVEYS = {"kelenderis": dict(lines=range(1, 21), dy=1.25, file=lambda i: DATA / "kelenderis" / f"k{i}.dat", title="Kelenderis"),
           "patara": dict(lines=range(1, 24), dy=1.0, file=lambda i: DATA / "patara" / f"A6_{i:02d}.dat", title="Patara A6")}
PROFILE = dict(file=DATA / "long_profile" / "long_profile.dat", drop=(63, 269, 287, 502, 529), h0=0.15 ** 0.5, g=0.1, rect=1,
               lam0=0.3, cool=0.4, iters=6, cv_iters=8)       # long Wenner profile (Figure 11, Table 3); lengths in electrode spacings
KINDS = {"voronoi": "voronoi", "triangle": "triangle", "rect": "rect2"}           # scheme -> name in dense_compare.build_all
CV_LINES, FOLDS, TARGET = (10, 9, 11), 5, 2.0
REPEATS = {"long_profile": 4}                                                # random partitions of the cross-validation, others: 1
DEPTHS = (0.5, 1.5)
NX = 121


def survey(name, line):
    from ert2d.io.dat_reader import read_dat
    if name == "long_profile":
        from real_cv import subset
        sv = read_dat(str(PROFILE["file"]))
        return subset(sv, np.setdiff1d(np.arange(sv.n_data), PROFILE["drop"]))
    return read_dat(str(SURVEYS[name]["file"](line)))


def job_list():
    """(survey, line, scheme, fold); fold -1 = all data, fold f = part f % FOLDS of random partition f // FOLDS."""
    jobs = [("patara", i, k, f) for i in CV_LINES for k in KINDS for f in range(FOLDS)]
    jobs += [("long_profile", 1, k, f) for f in range(-1, REPEATS["long_profile"] * FOLDS) for k in KINDS]
    return [(s, i, k, -1) for s, d in SURVEYS.items() for i in d["lines"] for k in KINDS] + jobs


def job_file(base, job):
    return base / "field" / "jobs" / ("{}_{}_{}_{}.pkl".format(*job))


def build_profile(sv):
    """Meshes of the long profile: scattered generators as in the ELRIS2D web application at its normal density (surface spacing h0, growing by
    g per metre of depth); triangles and blocks with the closest number of unknowns."""
    from ert2d.mesh.parameterize import prolong_padding, rect_parameterization
    from ert2d.mesh.scatter import scattered_triangles, scattered_voronoi
    from dense_compare import core_n

    def closest(n, values, build):
        return min(((abs(core_n(p, sv) - n), i, p) for i, p in enumerate(map(build, values))), key=lambda q: q[:2])[2]

    kw = dict(h0=PROFILE["h0"] * sv.spacing, g=PROFILE["g"])
    pms = {"voronoi": scattered_voronoi(sv, **kw)}
    n = core_n(pms["voronoi"], sv)
    pms["triangle"] = closest(n, np.arange(1.40, 1.56, 0.01), lambda s: scattered_triangles(sv, scale=float(s), **kw))
    pms["rect"] = prolong_padding(closest(n, np.arange(1.0, 2.0, 0.01), lambda q: rect_parameterization(sv, blocks_per_spacing=PROFILE["rect"], layer_factor=float(q))), sv)
    return pms


def prepare(args):
    """The meshes depend only on the electrodes, which are the same for all lines of a survey."""
    base, name = Path(args[0]), args[1]
    f = base / "field" / "mesh" / f"{name}.pkl"
    if not f.exists():
        from dense_compare import build_all
        f.parent.mkdir(parents=True, exist_ok=True)
        sv = survey(name, 1)
        if name == "long_profile":
            pms = build_profile(sv)
        else:
            a = build_all(sv)[0]
            pms = {k: a[q] for k, q in KINDS.items()}
        pickle.dump(dict(x=np.asarray(sv.electrode_x), z_max=float(sv.z_max), pms=pms), open(f, "wb"))
    return name


def run_job(args):
    base, job = Path(args[0]), args[1]
    name, line, kind, fold = job
    from scipy.interpolate import griddata
    from dense_compare import core_n
    from real_cv import subset
    from ert2d.inversion import invert
    from ert2d.inversion.regularization import fv_energy_laplacian
    from ert2d.viz.sections import flatten_cell_polys
    sv = survey(name, line)
    mesh = pickle.load(open(base / "field" / "mesh" / f"{name}.pkl", "rb"))
    assert np.array_equal(mesh["x"], np.asarray(sv.electrode_x)) and abs(mesh["z_max"] - float(sv.z_max)) < 1e-9, "line geometry differs from the mesh"
    pm = mesh["pms"][kind]
    tr, te = sv, None
    if fold >= 0:
        test = np.sort(np.random.default_rng(fold // FOLDS).permutation(sv.n_data)[fold % FOLDS::FOLDS])
        tr, te = subset(sv, np.setdiff1d(np.arange(sv.n_data), test)), subset(sv, test)
    C = fv_energy_laplacian(pm.cell_polys, pm.seeds if kind == "voronoi" else None)
    t0 = time.perf_counter()
    if name == "long_profile":                                               # fixed sequence of regularization parameters, the same for all schemes
        res = invert(tr, pm, C=C, roughness_form="C", max_iter=PROFILE["iters" if fold < 0 else "cv_iters"], tol=0.0, lambda_mode="cool", lam0=PROFILE["lam0"],
                     cool=PROFILE["cool"], rho_bound_factor=np.inf)
    else:
        res = invert(tr, pm, C=C, roughness_form="C", max_iter=pt.MAX_ITER, tol=0.0, target_rms=TARGET, rho_bound_factor=np.inf)
    t = time.perf_counter() - t0
    rms0 = lambda a, b: float(100 * np.sqrt(np.mean((np.log(a) - np.log(b)) ** 2)))
    row = dict(survey=name, line=line, kind=kind, fold=fold, n=core_n(pm, sv), fwd_node=int(res.space.n), rms=float(res.misfit),
               rms0=rms0(tr.rhoa, res.rhoa_calc), iters=len(res.history), t=t)
    out = dict(row=row, rms_start=float(res.history[0].misfit_before), history=[(h.lam, h.misfit_after, np.asarray(h.rho, np.float32)) for h in res.history])
    if te is not None:
        sig = lambda q: np.append(1.0 / q, np.exp(-np.mean(np.log(tr.rhoa))))[res.fwd_owner]
        P = [res.space.forward(sig(h.rho), te.quad).rhoa for h in res.history]        # prediction after every iteration
        out["cv_iter"] = [rms0(te.rhoa, q) for q in P]
        p = P[PROFILE["iters"] - 1] if name == "long_profile" else P[-1]
        row["cv"] = rms0(te.rhoa, p)
        out.update(test=test, residual=np.log(te.rhoa) - np.log(p))
    else:
        pv, ci = flatten_cell_polys(pm.cell_polys)
        x = np.linspace(mesh["x"].min(), mesh["x"].max(), NX)
        c, v = pm.p2[:, pm.t2].mean(axis=1), np.log10(res.rho_elem())
        slices = {}
        for d in DEPTHS:
            a = griddata((c[0], c[1]), v, (x, np.full(NX, -d)), method="linear")
            slices[d] = np.where(np.isfinite(a), a, griddata((c[0], c[1]), v, (x, np.full(NX, -d)), method="nearest"))
        out.update(poly_verts=pv, cell_idx=ci, rho_cell=np.asarray(res.rho_cell, float), rhoa_obs=np.asarray(sv.rhoa, float),
                   rhoa_calc=np.asarray(res.rhoa_calc, float), weights=np.asarray(res.weights, float), x=x, slices=slices)
    f = job_file(base, job)
    tmp = f.with_suffix(".tmp")
    pickle.dump(out, open(tmp, "wb"))
    os.replace(tmp, f)
    return row


def run(base, workers, only):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    (base / "field" / "jobs").mkdir(parents=True, exist_ok=True)
    jobs = [j for j in job_list() if not only or only in "_".join(map(str, j))]
    todo = [j for j in jobs if not job_file(base, j).exists()]
    print(f"{len(jobs)} jobs, {len(todo)} to run", flush=True)
    t0, bad = time.time(), 0
    with ProcessPoolExecutor(workers) as ex:
        list(ex.map(prepare, [(str(base), s) for s in sorted({j[0] for j in todo})]))
        fut = {ex.submit(run_job, (str(base), j)): j for j in todo}
        for k, f in enumerate(as_completed(fut), 1):
            try:
                r = f.result()
                print(f"{k}/{len(todo)} {time.time() - t0:.0f}s {'_'.join(map(str, fut[f]))} n {r['n']} rms {r['rms']:.2f} rms0 {r['rms0']:.2f} "
                      f"it {r['iters']} cv {r.get('cv', float('nan')):.2f} t {r['t']:.0f}s", flush=True)
            except Exception as e:                                              # noqa: BLE001
                bad += 1
                print(f"{k}/{len(todo)} FAILED {fut[f]}: {e!r}", flush=True)
    print(f"finished, {bad} failed, {time.time() - t0:.0f} s", flush=True)
    return bad


# ------------------------------------------------------------------------------------ results
def load(base, *job):
    return pickle.load(open(job_file(base, job), "rb"))


def cell_centres(rec):
    from shapely.geometry import Polygon
    n, a, c = len(rec["rho_cell"]), np.zeros(len(rec["rho_cell"])), np.zeros((len(rec["rho_cell"]), 2))
    for p, k in zip(rec["poly_verts"], rec["cell_idx"]):
        g = Polygon(p)
        a[k] += g.area
        c[k] += g.area * np.array(g.centroid.coords[0])
    assert np.all(a > 0) and len(a) == n
    return c / a[:, None]


def maps(base, name, d):
    """scheme -> log10 resistivity, one row per line: linear interpolation between the cell centres, one point per cell for every scheme
    (the stored slices use the centres of the mesh triangles, i.e. several points per Voronoi cell but one per triangular cell)."""
    from scipy.interpolate import griddata
    out = {}
    for k in KINDS:
        recs = [load(base, name, i, k, -1) for i in SURVEYS[name]["lines"]]
        c, x = cell_centres(recs[0]), recs[0]["x"]
        V = np.log10(np.array([r["rho_cell"] for r in recs])).T       # cells x lines, the mesh is the same for all lines
        q = np.column_stack([x, np.full(len(x), -d)])
        a, b = griddata(c, V, q, method="linear"), griddata(c, V, q, method="nearest")
        out[k] = np.where(np.isfinite(a), a, b).T
    return out


def tables(base):
    out = ["### Table 3 (long profile), with a five-fold cross-validation that is not part of the article (long profile: four random partitions; six iterations for the long profile, target 2% for Patara)", "",
           "| line | scheme | unknowns | forward nodes | time s | iterations | RMS % | RMS without weights % | cross-validation RMS % |", "|---|---|---|---|---|---|---|---|---|"]
    for s, i in [("long_profile", 1)] + [("patara", i) for i in CV_LINES]:
        for k in KINDS:
            r = load(base, s, i, k, -1)["row"]
            cv = [load(base, s, i, k, f)["row"]["cv"] for f in range(REPEATS.get(s, 1) * FOLDS)]
            out.append(f"| {'long profile' if s == 'long_profile' else f'A6_{i}'} | {pf.LAB[k]} | {r['n']} | {r['fwd_node']} | {r['t']:.1f} | {r['iters']} | {r['rms']:.2f} | {r['rms0']:.2f} | {np.mean(cv):.1f} ± {np.std(cv, ddof=1):.1f} |")
    out += ["", "### Table 4. Surveys, mean over the lines", "", "| survey | scheme | unknowns | mean RMS % | range | lines at target | mean RMS without weights % | mean time s |", "|---|---|---|---|---|---|---|---|"]
    for s, q in SURVEYS.items():
        for k in KINDS:
            r = [load(base, s, i, k, -1)["row"] for i in q["lines"]]
            m = np.array([z["rms"] for z in r])
            out.append(f"| {q['title']}, {len(r)} lines | {pf.LAB[k]} | {r[0]['n']} | {m.mean():.2f} | {m.min():.2f}–{m.max():.2f} | {np.sum(m <= TARGET)} | "
                       f"{np.mean([z['rms0'] for z in r]):.2f} | {np.mean([z['t'] for z in r]):.1f} |")
    out += ["", "### RMS (%) of every line (iterations)", "", "| survey | line | " + " | ".join(pf.LAB[k] for k in KINDS) + " |", "|---|---|---|---|---|"]
    for s, q in SURVEYS.items():
        for i in q["lines"]:
            r = [load(base, s, i, k, -1)["row"] for k in KINDS]
            out.append(f"| {s} | {i} | " + " | ".join(f"{z['rms']:.2f} ({z['iters']})" for z in r) + " |")
    out += ["", "### Correlation of the depth slices (log10 resistivity)", "", "| survey | depth m | Voronoi–triangular | Voronoi–rectangular | triangular–rectangular |", "|---|---|---|---|---|"]
    for s in SURVEYS:
        for d in DEPTHS:
            m = maps(base, s, d)
            c = lambda a, b: f"{np.corrcoef(m[a].ravel(), m[b].ravel())[0, 1]:.3f}"
            out.append(f"| {s} | {d} | {c('voronoi', 'triangle')} | {c('voronoi', 'rect')} | {c('triangle', 'rect')} |")
    (base / "field" / "tables.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


def limits(v, q=(2, 98)):
    """Percentiles of the resistivities rounded outwards to 1, 1.5, 2, 3, 4, 5, 6, 8 x 10^n."""
    s = np.array([m * 10.0 ** e for e in range(-1, 6) for m in (1, 1.5, 2, 3, 4, 5, 6, 8)])
    a, b = np.percentile(v, q)
    return float(s[s <= a * 1.02].max()), float(s[s >= b * 0.98].min())


def pseudosection(ax, sv, rhoa, lo, hi, labels=0, xstep=5, ticks=(0, 1, 2, 3)):
    """Contour map as in the ELRIS2D web application (server._grid_pseudo): linear interpolation of log10 rhoa inside the convex hull
    of the data points, filled between the limits of the colour bands, contour lines at these limits, data points and electrodes.
    labels = k: only every k-th limit has a contour line, with its value on it."""
    from matplotlib.patches import Polygon
    from matplotlib.path import Path as MPath
    from scipy.interpolate import griddata
    from scipy.spatial import ConvexHull
    x, z = np.asarray(sv.x_mid, float), np.abs(np.asarray(sv.pseudo_depth, float))
    ex, zmax = np.asarray(sv.electrode_x, float), 1.08 * z.max()
    sc = np.ptp(x) / np.ptp(z)                                       # equal weight of both axes in the triangulation
    X, Z = np.meshgrid(np.linspace(x.min(), x.max(), 640), np.linspace(z.min(), z.max(), 240))
    pts, v = np.column_stack([x, z * sc]), np.log10(rhoa)
    G = griddata(pts, v, (X, Z * sc), method="linear")
    G = np.where(np.isfinite(G), G, griddata(pts, v, (X, Z * sc), method="nearest"))
    G = np.clip(G, np.log10(lo) + 1e-9, np.log10(hi) - 1e-9)
    cm, nm = pf.cmap_norm(lo, hi)
    hull = ConvexHull(pts).vertices
    clip = Polygon(np.column_stack([x[hull], z[hull]]), transform=ax.transData)
    fill = ax.contourf(X, Z, G, levels=nm.boundaries, cmap=cm, norm=nm)
    inside = MPath(np.column_stack([x[hull], z[hull]])).contains_points(np.column_stack([X.ravel(), Z.ravel()])).reshape(X.shape)
    line = ax.contour(X, Z, np.where(inside, G, np.nan) if labels else G, levels=nm.boundaries[labels or 1:-1:labels or 1], colors=[(0, 0, 0, 0.8 if labels else 0.45)], linewidths=0.5 if labels else 0.35)
    for q in (fill, line):
        q.set_clip_path(clip)
    if labels:
        for q in ax.clabel(line, fontsize=5.5, inline=False, colors=pf.FG, fmt=lambda v: pf.number(10 ** v), use_clabeltext=False):
            q.set_rotation(0); q.set_bbox(dict(fc=(1, 1, 1, 0.75), ec="none", pad=0.6))
    ax.plot(x, z, ls="", marker="o", ms=1.0, mfc=pf.FG, mec="none", alpha=0.6)
    ax.plot(ex, np.zeros_like(ex), ls="", marker=[(-0.5, 1.1), (0.5, 1.1), (0, 0.1)], ms=2.6, mfc=pf.FG, mec="none", clip_on=False, zorder=10)
    ax.set_xlim(ex.min(), ex.max()); ax.set_ylim(zmax, 0)
    ax.set_xticks(np.arange(0, ex.max() + 0.1, xstep))
    ax.set_yticks([q for q in ticks if q <= zmax])


def panel_title(ax, s):
    ax.set_title(s, loc="left", fontsize=9, fontweight=600, color=pf.FG, pad=5)


def cross_plot(ax, recs, title):
    """Calculated against measured apparent resistivity for all schemes."""
    from matplotlib.ticker import FixedLocator, NullLocator
    a, b = limits(np.concatenate([q for r in recs.values() for q in (r["rhoa_obs"], r["rhoa_calc"])]), (0, 100))
    ax.plot([a, b], [a, b], color=pf.LINE, lw=0.8, zorder=1)
    for k, rec in recs.items():
        ax.plot(rec["rhoa_obs"], rec["rhoa_calc"], ls="", marker=pf.MARK[k], ms=2.4, mfc="none", mec=pf.COL[k], mew=0.5, alpha=0.7,
                label=f"{pf.LAB[k]} {rec['row']['rms']:.1f}%")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(a, b); ax.set_ylim(a, b)
    ticks = [q for q in ((10, 20, 40, 60, 100, 200) if b / a < 8 else (5, 10, 20, 50, 100, 200, 500)) if a <= q <= b]
    for q in (ax.xaxis, ax.yaxis):
        q.set_major_locator(FixedLocator(ticks)); q.set_minor_locator(NullLocator()); q.set_major_formatter(lambda z, _: f"{z:.0f}")
    panel_title(ax, title)
    ax.set_xlabel("Measured (Ω·m)"); ax.set_ylabel("Calculated (Ω·m)", labelpad=1)
    ax.legend(title="RMS", title_fontsize=6, alignment="left", fontsize=6, loc="upper left", handletextpad=0.1, borderaxespad=0.1, labelspacing=0.2, borderpad=0.1)


def fig_profile(base):
    """Long profile as in the web application: measured, calculated, models below each other with one scale; fit of all schemes at the bottom."""
    plt = pf.setup()
    sv = survey("long_profile", 1)
    recs = {k: load(base, "long_profile", 1, k, -1) for k in KINDS}
    v = recs["voronoi"]
    lo, hi = limits(np.concatenate([v["rhoa_obs"], *[r["rho_cell"] for r in recs.values()]]), (2, 98))
    low, row, gap = 0.42, 1.15, 0.72
    S = pf.Sheet(plt, sv, 1, 5, vgap=0.30, left=0.58, bottom=low + row + gap)
    for r, (lab, d) in enumerate((("(a) Measured apparent resistivity", v["rhoa_obs"]), ("(b) Calculated apparent resistivity, Voronoi model", v["rhoa_calc"]))):
        ax = S.panel(r, 0)
        pseudosection(ax, sv, d, lo, hi, labels=2, xstep=100, ticks=(0, 50, 100))
        ax.set_xticklabels([]); panel_title(ax, lab); ax.set_ylabel("Pseudodepth (m)")
    for r, (k, rec) in enumerate(recs.items(), start=2):
        ax = S.panel(r, 0)
        pf.section(ax, rec, sv, lo, hi)
        pf.frame(ax, sv, f"({'abcde'[r]}) {pf.LAB[k]} model, {rec['row']['n']} unknowns", xlabel=r == 4, xticks=r == 4)
        ax.set_yticks([0, 50, 100])
    S.bar(0, 4, 0, lo, hi)
    w, x0, g = 1.75, 0.55, 0.62
    cross_plot(S.box(x0, low, w, row), recs, "(f) Fit of all schemes")
    ax = S.box(x0 + w + g, low, w, row)
    for k, rec in recs.items():
        q = [rec["rms_start"]] + [h[1] for h in rec["history"]]
        ax.plot(range(len(q)), q, color=pf.COL[k], marker=pf.MARK[k], ms=3.4, mec="white", mew=0.4, lw=1.2)
    ax.set_ylim(0, None)
    ax.set_xlabel("Iteration"); ax.set_ylabel("RMS (%)"); ax.xaxis.get_major_locator().set_params(integer=True); panel_title(ax, "(g) Misfit")
    ax = S.box(x0 + 2 * (w + g), low, w, row)
    for k, rec in recs.items():
        ax.hist(100 * np.log(rec["rhoa_calc"] / rec["rhoa_obs"]), bins=np.arange(-20, 20.1, 2), histtype="step", color=pf.COL[k], lw=1.1)
    ax.set_xlabel("Relative residual (%)"); ax.set_ylabel("Readings"); panel_title(ax, "(h) Residuals")
    pf.save(S.fig, base, "Figure_11")
    plt.close(S.fig)


def fig_misfit(base):
    """Final RMS of every line of both surveys, all schemes."""
    plt = pf.setup()
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 1.9), layout="constrained", sharey=True)
    for ax, (s, q), lab in zip(axes, SURVEYS.items(), "ab"):
        for o, k in zip((-0.22, 0, 0.22), KINDS):
            ax.plot(np.array(q["lines"]) + o, [load(base, s, i, k, -1)["row"]["rms"] for i in q["lines"]], ls="", marker=pf.MARK[k], ms=3.6,
                    color=pf.COL[k], mec="white", mew=0.4, label=pf.LAB[k])
        ax.axhline(TARGET, color=pf.FG2, lw=0.8, ls=(0, (4, 3)), zorder=1)
        ax.set_ylim(0, None); ax.set_xticks([1, 5, 10, 15, 20]); ax.set_xlabel("Line")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e3e7ed", lw=0.7); ax.set_axisbelow(True)
        panel_title(ax, f"({lab}) {q['title']}, {len(q['lines'])} lines")
    axes[0].set_ylabel("RMS (%)"); axes[1].legend(fontsize=8, loc="upper right")
    pf.save(fig, base, "Figure_S4")
    plt.close(fig)


def fig_maps(base):
    from scipy.interpolate import RegularGridInterpolator
    from fair import footprint_polygon
    from shapely.geometry import LineString, Polygon
    plt = pf.setup()
    for name, fname, line in (("kelenderis", "Figure_12", 7), ("patara", "Figure_13", 20)):
        q, sv = SURVEYS[name], survey(name, 1)
        ex, y = np.asarray(sv.electrode_x, float), np.array([(i - 1) * q["dy"] for i in q["lines"]])
        x = np.linspace(ex.min(), ex.max(), NX)
        left, right, top, bottom, hgap, vgap = 0.45, 0.60, 0.24, 0.42, 0.16, 0.36
        w = (7.5 - left - right - 2 * hgap) / 3
        h = w * np.ptp(y) / np.ptp(ex)
        low, row, gap = 0.42, 1.05, 0.72                             # one example line below the maps
        bottom = low + row + gap
        H = top + bottom + 2 * h + vgap
        fig = plt.figure(figsize=(7.5, H))
        fp = Polygon(np.asarray(footprint_polygon(sv), float))
        XX, YY = np.linspace(ex.min(), ex.max(), 361), np.linspace(y.min(), y.max(), 301)
        for r, d in enumerate(DEPTHS):
            m = maps(base, name, d)
            lo, hi = limits(10 ** np.concatenate([v.ravel() for v in m.values()]))
            cm, nm = pf.cmap_norm(lo, hi)
            cover = fp.intersection(LineString([(ex.min() - 1, -d), (ex.max() + 1, -d)])).bounds
            y0 = H - top - (r + 1) * h - r * vgap
            for c, k in enumerate(KINDS):
                ax = fig.add_axes(((left + c * (w + hgap)) / 7.5, y0 / H, w / 7.5, h / H))
                V = RegularGridInterpolator((y, x), m[k])(tuple(np.meshgrid(YY, XX, indexing="ij")))
                ax.contourf(XX, YY, np.clip(V, np.log10(lo) + 1e-9, np.log10(hi) - 1e-9), levels=nm.boundaries, cmap=cm, norm=nm)
                ax.plot(*[g.ravel() for g in np.meshgrid(ex, y)], ls="", marker="o", ms=0.7, mfc=pf.FG, mec="none", alpha=0.45)
                for xc in (cover[0], cover[2]):
                    ax.axvline(xc, color=pf.FG, lw=0.7, ls=(0, (4, 3)), alpha=0.8)
                ax.axhline((line - 1) * q["dy"], color=pf.FG, lw=1.1)
                ax.set_xlim(ex.min(), ex.max()); ax.set_ylim(y.min(), y.max())
                ax.set_xticks(np.arange(0, ex.max() + 0.1, 10)); ax.set_yticks(np.arange(0, y.max() + 0.1, 5))
                ax.set_title(f"({'abcdef'[3 * r + c]}) {pf.LAB[k]}, {d} m", loc="left", fontsize=9, fontweight=600, color=pf.FG, pad=4)
                if c == 0:
                    ax.set_ylabel("y (m)")
                else:
                    ax.set_yticklabels([])
                if r == 1:
                    ax.set_xlabel("x (m)")
                else:
                    ax.set_xticklabels([])
            pf.colorbar(fig.add_axes(((left + 3 * w + 2 * hgap + 0.1) / 7.5, y0 / H, 0.1 / 7.5, h / H)), lo, hi)
        sl, recs = survey(name, line), {k: load(base, name, line, k, -1) for k in KINDS}
        lo, hi = limits(np.concatenate([recs["voronoi"]["rhoa_obs"], recs["voronoi"]["rhoa_calc"]]), (1, 99))
        wp, wc = 2.12, 1.45
        place = lambda x, wd: fig.add_axes((x / 7.5, low / H, wd / 7.5, row / H))
        lab = f"k{line}" if name == "kelenderis" else f"A6_{line}"
        for c, (tt, d) in enumerate(((f"(g) Measured, {lab}", "rhoa_obs"), ("(h) Calculated, Voronoi", "rhoa_calc"))):
            ax = place(left + c * (wp + 0.2), wp)
            pseudosection(ax, sl, recs["voronoi"][d], lo, hi, labels=3, xstep=10)
            panel_title(ax, tt); ax.set_xlabel("x (m)")
            if c == 0:
                ax.set_ylabel("Pseudodepth (m)")
            else:
                ax.set_yticklabels([])
        pf.colorbar(place(left + 2 * wp + 0.2 + 0.08, 0.1), lo, hi)
        cross_plot(place(7.5 - 0.12 - wc, wc), recs, "(i) Fit of all schemes")
        pf.save(fig, base, fname)
        plt.close(fig)


FIGS = {"profile": fig_profile, "maps": fig_maps, "misfit": fig_misfit}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["run", "tables", "plot"])
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", default="")
    ap.add_argument("--which", nargs="+", choices=list(FIGS), default=list(FIGS))
    a = ap.parse_args()
    if a.what == "run":
        sys.exit(1 if run(a.base, a.workers, a.only) else 0)
    elif a.what == "tables":
        tables(a.base)
    else:
        for w in a.which:
            FIGS[w](a.base)


if __name__ == "__main__":
    main()
