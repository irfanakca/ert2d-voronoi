"""Reviewer 3: (1) convergence and isotropy of the gradient-energy operator on the three cell types,
(2) linear point-spread functions and mesh imprint.

    python scripts/operator_tests.py --base RESULTS_V25 --out DIR
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import paper_tables as pt                        # sets the ERT_* environment
import model_suite as ms
import numpy as np
import scipy.linalg as sla
import shapely
from ert2d.inversion.regularization import fv_energy_laplacian
from ert2d.mesh import build_param_mesh
from ert2d.mesh.parameterize import rect_parameterization, prolong_padding

LX, LZ = (4.0, 46.0), (-5.5, -0.6)                # evaluation window for the energy (inside the domain)


def links(L):
    C = L.tocoo()
    k = C.row < C.col
    return C.row[k], C.col[k], -C.data[k]


def energy_error(pm, freq=1.0):
    """Relative error of the discrete energy of smooth fields.  The energy of a link is assigned to the link's
    midpoint and compared with the exact integral over the window (links inside the window: smooth cut-off)."""
    pts = pm.seeds if pm.kind == "voronoi" else np.array([[p.centroid.x, p.centroid.y] for p in pm.cell_polys])
    i, j, w = links(fv_energy_laplacian(pm.cell_polys, pm.seeds if pm.kind == "voronoi" else None))
    mid = 0.5 * (pts[i] + pts[j])
    # smooth window phi = sin^2 sin^2 -> integral of phi |grad m|^2 is a boundary-free functional
    def phi(x, z):
        u, v = (x - LX[0]) / (LX[1] - LX[0]), (z - LZ[0]) / (LZ[1] - LZ[0])
        return np.where((u > 0) & (u < 1) & (v > 0) & (v < 1), np.sin(np.pi * u) ** 2 * np.sin(np.pi * v) ** 2, 0.0)
    x, z = np.linspace(*LX, 1201), np.linspace(*LZ, 601)
    X, Z = np.meshgrid(x, z)
    out = {}
    for a in (0, 30, 60, 90, 120, 150):                       # plane field: isotropy; cosine field: convergence
        c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
        f = lambda p: p[:, 0] * c + p[:, 1] * s               # noqa: E731
        out[f"plane{a}"] = float((w * phi(*mid.T) * (f(pts)[i] - f(pts)[j]) ** 2).sum() / (phi(X, Z).mean() * np.diff(LX)[0] * -(LZ[0] - LZ[1])) - 1)
    k = 2 * np.pi / 12.0 * freq
    f = lambda x, z: np.sin(k * x) * np.cos(k * z)           # noqa: E731
    g2 = (k * np.cos(k * X) * np.cos(k * Z)) ** 2 + (k * np.sin(k * X) * np.sin(k * Z)) ** 2
    exact = np.trapezoid(np.trapezoid(phi(X, Z) * g2, x), z)
    m = f(*pts.T)
    out["wave"] = float((w * phi(*mid.T) * (m[i] - m[j]) ** 2).sum() / exact - 1)
    return out


def psf(pm, sv, targets, dof):
    """Columns of the linear resolution operator about a homogeneous half-space, for a point-like anomaly of
    0.5 m x 0.5 m; lambda is chosen per scheme so that trace(R) = dof (same number of resolved parameters)."""
    from ert2d.fem import forward_mesh
    fm = forward_mesh(pm)
    rho = np.full(pm.n_param, 100.0)
    _, J = fm.space.jacobian(fm.sigma(rho, 0.01), sv.quad, rho, fm.cell_elements)
    L = fv_energy_laplacian(pm.cell_polys, pm.seeds if pm.kind == "voronoi" else None).toarray()
    L += 1e-6 * np.trace(L) / len(L) * np.eye(len(L))
    w, V = sla.eigh(J.T @ J, L)
    w = np.clip(w, 0, None)
    lo, hi = -12.0, 6.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if (w / (w + 10 ** mid)).sum() > dof else (lo, mid)
    lam = 10 ** lo
    # response of the point anomaly on a common fine mesh, the same data for all schemes
    G = V @ ((V.T @ J.T) / (w + lam)[:, None])
    return G, lam


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    g, spec = pt.geometry("step"), ms.SPECS["step"]()
    res = dict(energy=[], psf=[])
    for f in (1, 2, 4, 8):                                    # uniform refinement of cell size, grading fixed towards 1
        kw = dict(wing=3.0, h_grad=1.15 ** (1 / f), surface_h=1.0 / f, padding="free")
        pms = dict(voronoi=build_param_mesh(g, kind="voronoi", **kw), triangle=build_param_mesh(g, kind="triangle", **kw),
                   rect=rect_parameterization(g, blocks_per_spacing=f, layer_factor=1.15 ** (1 / f)))
        for k, pm in pms.items():
            n_in = sum(LX[0] < p.centroid.x < LX[1] and LZ[0] < p.centroid.y < LZ[1] for p in pm.cell_polys)
            r = dict(level=f, kind=k, n=len(pm.cell_polys), n_window=int(n_in), **energy_error(pm))
            res["energy"].append(r)
            p = [r[q] for q in r if q.startswith("plane")]
            print(f, k, n_in, f"wave {100 * r['wave']:+.2f}%  plane fields {100 * min(p):+.1f} .. {100 * max(p):+.1f}% (spread {100 * (max(p) - min(p)):.2f})", flush=True)
            json.dump(res, open(a.out / "operator.json", "w"), indent=1)

    # ---- point spread
    import pickle
    from ert2d.fem import forward_mesh
    from shapely.geometry import box
    tune = pickle.load(open(a.base / "tables" / "prep" / "step.pkl", "rb"))["tune"]
    fine = prolong_padding(rect_parameterization(g, blocks_per_spacing=2, layer_factor=1.0), g)       # 0.5 m wide blocks
    fm = forward_mesh(fine)
    rho = np.full(fine.n_param, 100.0)
    _, Jf = fm.space.jacobian(fm.sigma(rho, 0.01), g.quad, rho, fm.cell_elements)
    fc = np.array([[p.centroid.x, p.centroid.y] for p in fine.cell_polys])
    fa = np.array([p.area for p in fine.cell_polys])
    xs, zs = np.arange(0.125, 50, 0.25), -np.arange(0.05, 6.2, 0.1)
    X, Z = np.meshgrid(xs, zs)
    pts = shapely.points(X.ravel(), Z.ravel())
    maps = {}
    for name, mesh in (("Voronoi", "v"), ("Triangular", "t_eq"), ("Rect. (1/spacing)", "r1_eq")):
        pm = pt.build("step", mesh, "base", g, tune, spec)[0]
        G, lam = psf(pm, g, None, 60.0)
        tree = shapely.STRtree(pm.cell_polys)
        own = np.full(X.size, -1)
        q = tree.query(pts, predicate="intersects")
        own[q[0]] = q[1]
        for x0 in np.arange(15.0, 35.01, 1.25):
            for d in (0.75, 1.5, 2.5, 3.5):
                t = (np.abs(fc[:, 0] - x0) < 0.51) & (np.abs(fc[:, 1] + d) < 0.35)
                m = G @ (Jf[:, t].sum(1))
                F = np.where(own >= 0, m[own], np.nan).reshape(X.shape)
                if abs(x0 - 25) < 1e-9:
                    maps[name, d] = F
                W = np.where(np.isfinite(F), np.clip(F, 0, None), 0) ** 2
                cx, cz = (W * X).sum() / W.sum(), (W * Z).sum() / W.sum()
                tx, tz = np.average(fc[t], axis=0, weights=fa[t])
                res["psf"].append(dict(kind=name, x=float(x0), depth=d, n_t=int(t.sum()), amp=float(np.nanmax(F)), dx=float(cx - tx), dz=float(cz - tz),
                                       width=float(np.sqrt((W * ((X - cx) ** 2)).sum() / W.sum())), height=float(np.sqrt((W * ((Z - cz) ** 2)).sum() / W.sum())), lam=float(lam)))
    print("\n| depth | scheme | amplitude (mean ± sd over 17 positions) | lateral offset rms m | depth offset m | width m | height m |")
    for d in (0.75, 1.5, 2.5, 3.5):
        for k in dict.fromkeys(r["kind"] for r in res["psf"]):
            v = [r for r in res["psf"] if r["kind"] == k and r["depth"] == d]
            q = lambda s: np.array([r[s] for r in v])         # noqa: E731
            print(f"| {d} | {k} | {q('amp').mean():.3f} ± {q('amp').std(ddof=1):.3f} | {np.sqrt((q('dx') ** 2).mean()):.2f} | {q('dz').mean():+.2f} | {q('width').mean():.2f} | {q('height').mean():.2f} | cells {v[0]['n_t']}")
    json.dump(res, open(a.out / "operator.json", "w"), indent=1)
    np.savez_compressed(a.out / "psf_maps.npz", xs=xs, zs=zs, **{f"{k}|{d}": F for (k, d), F in maps.items()})


if __name__ == "__main__":
    main()
