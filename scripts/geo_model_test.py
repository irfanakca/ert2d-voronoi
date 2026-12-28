"""Geologically motivated synthetic test: undulating high-resistivity basement under a
conductive overburden that contains resistive rectangular blocks.

The synthetic data are computed on a mesh whose edges coincide EXACTLY with the
interface and the block boundaries (conforming PSLG mesh built with Triangle,
region attributes = resistivities, no resampling of the model).  The three
parameterizations are then inverted on their own meshes at an equal number of
unknowns and compared on a common grid.

    python scripts/geo_model_test.py --targets 432 700 --seeds 42 1 2 3 4 --out ../../results_v9/geo
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib                                                    # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                      # noqa: E402
import triangle as tr                                                # noqa: E402
from shapely.geometry import LineString, MultiLineString, Point, box  # noqa: E402

from ert2d.fem import model_response                                 # noqa: E402
from ert2d.inversion import invert                                   # noqa: E402
from ert2d.inversion.regularization import grid_laplacian, voronoi_smoothness  # noqa: E402
from ert2d.io.dat_reader import read_dat                             # noqa: E402
from ert2d.viz.sections import format_log_colorbar, model_section_from_arrays  # noqa: E402
from fair import fit_colorbar, footprint_polygon, grid_error, operator_for, tuned_builder             # noqa: E402
from synthetic_truth import DEFAULT_GEOMETRY, add_noise              # noqa: E402

RHO_OVER, RHO_BASE, RHO_BLOCK = 50.0, 400.0, 1000.0
BLOCKS = [(14.0, 20.0, -1.9, -0.6), (44.0, 48.0, -2.1, -0.6)]      # xmin, xmax, zmin, zmax
NAME = {"rect": "Rectangular", "triangle": "Triangular", "voronoi": "Voronoi"}
ORDER = ("voronoi", "triangle", "rect")
DEXAG = 4.0
plt.rcParams.update({"font.size": 15, "axes.labelsize": 16, "xtick.labelsize": 14, "ytick.labelsize": 14})


def interface_z(x):
    x = np.asarray(x, float)
    return -3.6 + 0.7 * np.sin(2 * np.pi * x / 40.0) + 0.3 * np.sin(2 * np.pi * x / 17.0 + 1.0)


def true_rho(x, z):
    x, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(z, float))
    rho = np.where(z < interface_z(x), RHO_BASE, RHO_OVER)
    for x0, x1, z0, z1 in BLOCKS:
        rho = np.where((x >= x0) & (x <= x1) & (z >= z0) & (z <= z1), RHO_BLOCK, rho)
    return rho


def build_true_mesh(survey, wing=5.0, depth_factor=4.0, surface_h=None, grad=1.12):
    sp = float(survey.spacing)
    xe = np.asarray(survey.electrode_x, float)
    x0, x1 = xe.min() - wing * sp, xe.max() + wing * sp
    zbot = -depth_factor * float(survey.z_max)
    h0 = surface_h or sp / 4.0
    xs = np.unique(np.concatenate([np.arange(x0, x1 + 1e-9, sp / 2.0), xe]))
    xi = np.arange(x0, x1 + 1e-9, 0.5)
    verts, segs = [], []

    def add(p):
        verts.append(p); return len(verts) - 1

    top = [add((x, 0.0)) for x in xs]
    iface = [add((x, float(interface_z(x)))) for x in xi]
    br = add((x1, zbot)); bl = add((x0, zbot))
    segs += [(a, b) for a, b in zip(top[:-1], top[1:])]
    segs += [(top[-1], iface[-1]), (iface[-1], br), (br, bl), (bl, iface[0]), (iface[0], top[0])]
    segs += [(a, b) for a, b in zip(iface[:-1], iface[1:])]
    for bx0, bx1, bz0, bz1 in BLOCKS:
        c = [add((bx0, bz0)), add((bx1, bz0)), add((bx1, bz1)), add((bx0, bz1))]
        segs += [(c[i], c[(i + 1) % 4]) for i in range(4)]
    # graded interior points (finer at the surface), kept away from the constrained edges
    constrained = [LineString([verts[a], verts[b]]) for a, b in segs]
    from shapely.ops import unary_union
    cu = unary_union(constrained)
    pts = []
    h, z = h0, -h0
    while z > zbot + h:
        for x in np.arange(x0 + h / 2.0, x1 - h / 4.0, h):
            if cu.distance(Point(x, z)) > 0.25 * h:
                pts.append((x, z))
        h *= grad
        z -= h
    for p in pts:
        add(p)
    regions = [[x0 + 1.0, -0.15, 1, 0], [0.5 * (x0 + x1), zbot + 2.0, 2, 0]]
    regions += [[0.5 * (a + b), 0.5 * (c + d), 3, 0] for a, b, c, d in BLOCKS]
    out = tr.triangulate({"vertices": np.array(verts), "segments": np.array(segs), "regions": regions}, "pq28A")
    P = np.ascontiguousarray(out["vertices"].T, float)
    T = np.ascontiguousarray(out["triangles"].T)
    attr = out["triangle_attributes"].ravel().astype(int)
    rho = np.select([attr == 1, attr == 2, attr == 3], [RHO_OVER, RHO_BASE, RHO_BLOCK])
    return P, T, rho, np.column_stack([xe, np.zeros_like(xe)])


def synth_data(survey, seeds_noise, noise):
    P, T, rho, elec = build_true_mesh(survey)
    d = np.linalg.norm(P.T[:, None, :] - elec[None], axis=2)
    elec_nodes = d.argmin(axis=0)
    assert np.all(d[elec_nodes, np.arange(len(elec))] < 1e-6), "electrodes must be mesh nodes"
    rhoa = model_response(P, T, elec_nodes, rho, survey)
    out = []
    for seed in seeds_noise:
        rng = np.random.default_rng(seed)
        sv = dataclasses.replace(survey, rhoa=add_noise(rhoa, noise, rng))
        sv.__post_init__()
        out.append(sv)
    return out, (P, T, rho)


def metrics(survey, pm, kind, res):
    if kind == "rect" and hasattr(pm, "n_rows"):
        C = grid_laplacian(pm.n_rows, pm.n_cols)
    else:
        C = voronoi_smoothness(pm.cell_polys, edge_only=kind != "voronoi")
    return dict(n=int(pm.n_param), rms=float(res.misfit), iters=len(res.history), err=grid_error(pm, res.rho_cell, true_rho, survey),
                nnb=float((np.asarray((np.abs(C) > 1e-12).sum(1)).ravel() - 1).mean()))


def outline(ax, x_lim):
    xi = np.linspace(*x_lim, 400)
    ax.plot(xi, interface_z(xi), color="k", lw=1.6, zorder=6)
    from matplotlib.patches import Rectangle
    for x0, x1, z0, z1 in BLOCKS:
        ax.add_patch(Rectangle((x0, z0), x1 - x0, z1 - z0, fill=False, ec="k", lw=1.6, zorder=6))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", type=int, nargs="+", default=[432, 700])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 1, 2, 3, 4])
    ap.add_argument("--noise", type=float, default=0.03)
    ap.add_argument("--max-iter", type=int, default=10)
    ap.add_argument("--target", type=float, default=None, help="target RMS %% (default: the noise level)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    geometry = read_dat(DEFAULT_GEOMETRY)
    surveys, (P, T, rho) = synth_data(geometry, a.seeds, a.noise)
    print(f"true mesh: {P.shape[1]} nodes, {T.shape[1]} triangles; {geometry.n_data} data", flush=True)
    summary = {}
    for target in a.targets:
        build, cfg = tuned_builder(geometry, target)
        print("target", target, json.dumps(cfg), flush=True)
        rows = {k: [] for k in ORDER}
        first = {}
        for si, sv in enumerate(surveys):
            for kind in ORDER:
                pm = build(sv, kind)
                res = invert(sv, pm, max_iter=a.max_iter, tol=0.0, target_rms=(a.target if a.target is not None else 100 * a.noise), C=operator_for(pm, kind))
                m = metrics(sv, pm, kind, res)
                rows[kind].append(m)
                if si == 0:
                    first[kind] = (pm, res, m)
        summary[target] = {}
        for kind in ORDER:
            e = np.array([r["err"] for r in rows[kind]]); s = np.array([r["rms"] for r in rows[kind]])
            summary[target][kind] = dict(n=rows[kind][0]["n"], err_mean=float(e.mean()), err_sd=float(e.std(ddof=1)),
                                         rms_mean=float(s.mean()), nnb=rows[kind][0]["nnb"], err_first=float(e[0]))
            print(f"  {kind:9s} n={rows[kind][0]['n']:4d}  err {e.mean():.4f} +/- {e.std(ddof=1):.4f}  RMS {s.mean():.2f}  iters {np.mean([r['iters'] for r in rows[kind]]):.1f}", flush=True)
        # figure for the first noise realization
        ex = np.asarray(geometry.electrode_x, float)
        x_lim = (float(ex.min()), float(ex.max())); z_lim = float(geometry.z_max)
        xg = np.linspace(*x_lim, 600); zg = np.linspace(-z_lim, 0, 300)
        X, Z = np.meshgrid(xg, zg)
        lo, hi = 30.0, 1200.0
        fig, axes = plt.subplots(2, 2, figsize=(14, 7.4), layout="constrained")
        ax = axes[0, 0]
        im = ax.pcolormesh(X, Z, np.log10(true_rho(X, Z)), cmap="turbo", vmin=np.log10(lo), vmax=np.log10(hi), shading="auto")
        ax.plot(ex, np.zeros_like(ex), "v", color="0.1", ms=5, clip_on=False)
        fp = footprint_polygon(geometry)
        from matplotlib.patches import Polygon as _Poly
        im.set_clip_path(_Poly(fp, transform=ax.transData))
        ax.set_aspect(DEXAG); ax.set_xlim(*x_lim); ax.set_ylim(-z_lim, 0)
        ax.set_xlabel("Distance (m)"); ax.set_ylabel("Depth (m)")
        ax.set_title("(a) True model", loc="left", fontweight="bold", fontsize=15)
        from ert2d.viz.sections import flatten_cell_polys
        for ax, kind, lab in zip((axes[0, 1], axes[1, 0], axes[1, 1]), ORDER, "bcd"):
            pm, res, m = first[kind]
            pv, ci = flatten_cell_polys(pm.cell_polys)
            model_section_from_arrays(pv, ci, res.rho_cell, ax=ax, electrodes=ex, depth_exaggeration=DEXAG,
                                      x_lim=x_lim, z_lim=z_lim, colorbar=False, clim=(lo, hi), title=None, clip_verts=fp)
            outline(ax, x_lim)
            ax.set_title(f"({lab}) {NAME[kind]}: RMS {m['rms']:.2f}%, error {m['err']:.3f}", loc="left",
                         fontweight="bold", fontsize=15)
        cb = fig.colorbar(im, ax=axes.ravel().tolist(), location="right")
        format_log_colorbar(cb); cb.set_label(r"$\rho$ ($\Omega\cdot$m)")
        fit_colorbar(fig, cb, axes)
        fig.savefig(a.out / f"geo_{target}.png", dpi=200)
        plt.close(fig)
    (a.out / "geo_summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
