"""Additional tests asked for by the reviewers (JAG revision).

    diag    rectangular grids with diagonal roughness links (Farquharson 2008; Loke & Dahlin 2010)
    noise   other noise levels, noise that grows with the geometric factor, single arrays
    rand    many random models, one noise realization each (paired significance test)
    seedpos sensitivity of the Voronoi and triangular schemes to the position of the generators
    centre  extra node at every cell centroid

    python scripts/review_tests.py run    --out DIR --base RESULTS_V25 [--groups diag noise ...] [--workers 8]
    python scripts/review_tests.py report --out DIR --base RESULTS_V25
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import pickle
import sys
import time
from pathlib import Path

import paper_tables as pt                       # sets the ERT_* environment
import model_suite as ms
import numpy as np
import scipy.sparse as sp

SEEDS = pt.SEEDS
N_RANDOM = 60
R_NOISE = 0.0045            # resistance noise (ohm) of the geometric-factor noise model; 2 % proportional part
GROUPS = ("rand", "diag", "noise", "seedpos", "centre")


# ------------------------------------------------------------------ operators
def diagonal_laplacian(L, n_rows, n_cols, theta=None):
    """Add links to the diagonal neighbours of a structured grid (index = col * n_rows + row).

    ``theta=None``: every diagonal link gets unit weight (use with the unit-weight operator).
    Otherwise the axial weights are partly transferred to the diagonals so that the sum still
    approximates the gradient energy: per vertex, ``wd = theta/2 * min(w of the four edges)`` on both
    diagonals, and ``wd`` is taken off each of the four edges (theta = 1/3 on squares: nine-point stencil)."""
    W = (-sp.triu(L, 1)).todok()
    idx = lambda r, c: c * n_rows + r                                        # noqa: E731
    D = sp.dok_matrix(W.shape)
    for c in range(n_cols - 1):
        for r in range(n_rows - 1):
            a, b, e, f = idx(r, c), idx(r + 1, c), idx(r, c + 1), idx(r + 1, c + 1)
            edges = [(a, b), (e, f), (a, e), (b, f)]
            wd = 1.0 if theta is None else 0.5 * theta * min(-L[i, j] for i, j in edges)
            for i, j in ((a, f), (min(b, e), max(b, e))):
                D[i, j] += wd
            if theta is not None:
                for i, j in edges:
                    D[i, j] -= wd
    W = (W + D).tocsr()
    assert W.min() >= -1e-12
    W = W + W.T
    return (sp.diags(np.asarray(W.sum(1)).ravel()) - W).tocsr()


# ------------------------------------------------------------------ random models
def spec_random(k):
    """Layer over a basement with a random interface (steps, slopes or undulation) and one to three random bodies."""
    from shapely import affinity
    from shapely.geometry import Point, Polygon, box
    g = np.random.default_rng(1000 + k)
    x0, x1 = -5.0, 55.0
    bg = float(np.exp(g.uniform(np.log(30), np.log(300))))
    ratio = lambda lo, hi: float(np.exp(g.uniform(np.log(lo), np.log(hi)) * g.choice([-1, 1])))      # noqa: E731
    kind = g.choice(["steps", "slopes", "waves"])
    if kind == "waves":
        xs = np.arange(x0, x1 + 1e-9, 0.5)
        z = g.uniform(3.0, 4.5) + g.uniform(0.3, 1.2) * np.sin(2 * np.pi * xs / g.uniform(12, 30) + g.uniform(0, 6.28))
        pts = list(zip(xs, -z))
    else:
        xk = np.sort(np.r_[x0, g.uniform(4, 46, g.integers(2, 5)), x1])
        zk = g.uniform(1.8, 5.6, len(xk))
        if kind == "slopes":
            pts = list(zip(xk, -zk))
        else:
            pts = [p for a, b, z in zip(xk[:-1], xk[1:], zk) for p in ((a, -z), (b, -z))]
    base = Polygon([(x0, -60.0)] + pts + [(x1, -60.0)]).buffer(0)
    shapes, objects = [("basement", bg * ratio(3, 10), base)], []
    placed = []
    want = int(g.integers(1, 4))
    for _ in range(200):
        if len(placed) == want:
            break
        w, h = g.uniform(2.0, 7.0), g.uniform(1.0, 2.5)
        cx, cz = g.uniform(8, 42), -(0.5 + h / 2 + g.uniform(0, 1.6))
        t = g.integers(3)
        if t == 0:
            p = box(cx - w / 2, cz - h / 2, cx + w / 2, cz + h / 2)
        elif t == 1:
            p = affinity.scale(Point(cx, cz).buffer(0.5, 8), w, h)
        else:
            th = np.linspace(0, 2 * np.pi, 25)[:-1]
            r = 1 + 0.25 * np.cos(3 * th + g.uniform(0, 6)) + 0.12 * np.sin(5 * th)
            p = Polygon(np.c_[cx + 0.5 * w * r * np.cos(th), cz + 0.5 * h * r * np.sin(th)])
        p = affinity.rotate(p, g.uniform(-30, 30))
        if p.bounds[3] > -0.4 or any(p.distance(q) < 1.5 for q in placed):
            continue
        placed.append(p)
        shapes.append((f"body{len(placed)}", bg * ratio(3, 10), p))
    return dict(name="step", n_el=51, spacing=1.0, bg=bg, noise=0.03, div=1.0, shapes=shapes, objects=objects, grid=1e-3, desc=f"random {k} {kind}")


def spec_of(model):
    return spec_random(int(model[4:])) if model.startswith("rand") else ms.SPECS[model]()


def prep(base, out, model):
    if not model.startswith("rand"):
        return pickle.load(open(base / "tables" / "prep" / f"{model}.pkl", "rb"))
    f = out / "prep" / f"{model}.pkl"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        rhoa = ms.synth_data(pt.geometry("step"), spec_of(model), [])[1]
        p = dict(rhoa=np.asarray(rhoa, float), tune=prep(base, out, "step")["tune"])         # same electrodes as "step"
        tmp = f.with_suffix(f".{os.getpid()}.tmp")
        pickle.dump(p, open(tmp, "wb"))
        os.replace(tmp, f)
    return pickle.load(open(f, "rb"))


def geometry(model):
    return pt.geometry("step" if model.startswith("rand") else model)


# ------------------------------------------------------------------ jobs: (group, model, mesh, case, seed)
def job_list(groups):
    J = []
    if "rand" in groups:
        J += [("rand", f"rand{k}", m, "base", k) for k in range(N_RANDOM) for m in ("v", "t_eq", "r1_eq", "t", "r1")]
    if "diag" in groups:
        for m in ("step", "basin", "blob", "arch", "emb"):
            for mesh in ("r1_eq", "r2_eq", "r1", "r2") + (("r1_free",) if m == "emb" else ()):
                J += [("diag", m, mesh, c, s) for c in ("unitdiag", "geodiag") for s in SEEDS]
    if "noise" in groups:
        J += [("noise", m, mesh, c, s) for m in ("step", "blob") for mesh in ("v", "t_eq", "r1_eq")
              for c in ("n1", "n5", "kmed", "kerr", "wenner", "schlum", "dipole") for s in SEEDS]
    if "seedpos" in groups:
        J += [("seedpos", m, mesh, f"j{k}", 42) for m in ("step", "blob") for mesh in ("v", "t") for k in range(10)]
    if "centre" in groups:
        J += [("centre", m, "v", c, s) for m in ("step", "blob") for c in ("without", "with") for s in SEEDS]
    return J


def job_file(out, job):
    return out / "jobs" / ("_".join(map(str, job)) + ".pkl")


def geometric_factor(quad, x):
    c1, c2, p1, p2 = np.asarray(quad).T
    d = lambda a, b: np.abs(x[a] - x[b])                                      # noqa: E731
    return np.abs(2 * np.pi / (1 / d(c1, p1) - 1 / d(c1, p2) - 1 / d(c2, p1) + 1 / d(c2, p2)))


def array_rows(name, n_el=51):
    """Row ranges of the three arrays in model_suite.write_geometry."""
    w = sum(n_el - 3 * a for a in range(1, min(12, (n_el - 1) // 4) + 1))
    s = sum(n_el - 2 * n - 1 for n in range(1, 15))
    d = sum(n_el - n - 2 for n in range(1, 9))
    a, b = {"wenner": (0, w), "schlum": (w, w + s), "dipole": (w + s, w + s + d)}[name]
    return np.arange(a, b), w + s + d


def run_job(args):
    base, out, job = Path(args[0]), Path(args[1]), args[2]
    group, model, mesh, case, seed = job
    from ert2d.inversion import invert
    from ert2d.inversion.regularization import fv_energy_laplacian, grid_laplacian
    from ert2d.inversion.weights import median_deviation_weights
    from ert2d.viz.sections import flatten_cell_polys
    from real_cv import subset
    P, g, spec = prep(base, out, model), geometry(model), spec_of(model)
    rng = np.random.default_rng(seed)
    sigma = np.full(len(P["rhoa"]), {"n1": 0.01, "n5": 0.05}.get(case, 0.03))
    if case in ("kmed", "kerr"):
        K = geometric_factor(g.quad, np.asarray(g.electrode_x, float))
        sigma = np.hypot(0.02, R_NOISE * K / P["rhoa"])
    sv = dataclasses.replace(g, rhoa=P["rhoa"] * np.exp(sigma * rng.standard_normal(len(sigma))))
    sv.__post_init__()
    if group == "seedpos":
        import importlib
        tm = importlib.import_module("ert2d.mesh.triangulate")
        orig, jr = tm._graded_points, np.random.default_rng(500 + int(case[1:]))

        def jittered(domain, h_grad, h0, x_stretch=1.0):
            p = orig(domain, h_grad, h0, x_stretch)
            for z in np.unique(p[:, 1]):
                q = p[:, 1] == z
                h = np.diff(p[q, 0]).min() if q.sum() > 1 else h0
                p[q, 0] += h * jr.uniform(-0.5, 0.5)                       # random phase of every row of generators
            x0, x1 = domain.x_bounds
            return p[(p[:, 0] > x0 + 0.05) & (p[:, 0] < x1 - 0.05)]
        tm._graded_points = jittered
    try:
        if case == "with":
            from ert2d.mesh import build_param_mesh
            pm = build_param_mesh(sv, kind="voronoi", wing=3.0, h_grad=1.15, surface_h=sv.spacing / spec["div"], padding="prolong", centroid_nodes=True)
        else:
            pm = pt.build(model, mesh, "base", sv, P["tune"], spec)[0]
    finally:
        if group == "seedpos":
            tm._graded_points = orig
    if case == "unitdiag":
        C = diagonal_laplacian(grid_laplacian(pm.n_rows, pm.n_cols), pm.n_rows, pm.n_cols)
    else:
        C = fv_energy_laplacian(pm.cell_polys, pm.seeds if pm.kind == "voronoi" else None)
        if case == "geodiag":
            C = diagonal_laplacian(C, pm.n_rows, pm.n_cols, theta=0.5)
    data, w, target = sv, "median", 100 * float(sigma[0])
    if case in ("wenner", "schlum", "dipole"):
        rows, total = array_rows(case)
        assert total == sv.n_data
        data = subset(sv, rows)
    elif case == "kerr":
        w, target = 0.03 / sigma, 3.0
    elif case == "kmed":
        target = float(100 * np.sqrt(np.mean((median_deviation_weights(sv.rhoa) * sigma) ** 2)))
    t0 = time.perf_counter()
    res = invert(data, pm, C=C, roughness_form="C", max_iter=pt.MAX_ITER, tol=0.0, target_rms=target, rho_bound_factor=np.inf, data_weights=w)
    row = dict(group=group, model=model, mesh=mesh, case=case, seed=seed, n=ms.core_n(pm, sv), fwd_node=int(res.space.n), rms=float(res.misfit),
               target=target, iters=len(res.history), t=time.perf_counter() - t0, sigma_med=float(np.median(sigma)), sigma_max=float(sigma.max()))
    row.update(ms.evaluate(spec, sv, pm, res.rho_cell))
    if model == "emb":
        from embedded_model_test import interface_z
        from fair import grid_field
        xs, zs, F, _ = grid_field(pm, res.rho_cell, sv, dx=0.25 * sv.spacing, dz=0.1 * sv.spacing)
        X, Z = np.meshgrid(xs, zs)
        D, lay = F - ms.true_log10(spec, X, Z), Z > interface_z(X)
        row["err_layer"] = float(np.sqrt(np.nanmean(D[lay] ** 2)))
    m = np.log(res.rho_cell)
    row["rough"] = float(m @ (C @ m))
    pv, ci = flatten_cell_polys(pm.cell_polys)
    f = job_file(out, job)
    tmp = f.with_suffix(".tmp")
    pickle.dump(dict(row=row, poly_verts=pv, cell_idx=ci, rho_cell=np.asarray(res.rho_cell, float)), open(tmp, "wb"))
    os.replace(tmp, f)
    return row


def run(base, out, groups, workers, limit=None):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    (out / "jobs").mkdir(parents=True, exist_ok=True)
    todo = [j for j in job_list(groups) if not job_file(out, j).exists()][:limit]
    print(len(todo), "to run", flush=True)
    t0, bad = time.time(), 0
    with ProcessPoolExecutor(workers) as ex:
        fut = {ex.submit(run_job, (str(base), str(out), j)): j for j in todo}
        for k, f in enumerate(as_completed(fut), 1):
            try:
                r = f.result()
                print(f"{k}/{len(todo)} {time.time() - t0:.0f}s {'_'.join(map(str, fut[f]))} n {r['n']} err {r['err']:.3f} rms {r['rms']:.2f}/{r['target']:.2f} it {r['iters']} t {r['t']:.0f}", flush=True)
            except Exception as e:                                              # noqa: BLE001
                bad += 1
                print(f"{k}/{len(todo)} FAILED {fut[f]}: {e!r}", flush=True)
    print(f"finished, {bad} failed, {time.time() - t0:.0f} s", flush=True)
    return bad


# ------------------------------------------------------------------ report
def report(base, out):
    from scipy.stats import wilcoxon
    rows = [pickle.load(open(f, "rb"))["row"] for f in sorted((out / "jobs").glob("*.pkl"))]
    json.dump(rows, open(out / "rows.json", "w"), indent=1)
    ref = json.load(open(base / "tables" / "rows.json"))
    sel = lambda **k: [r for r in rows if all(r[q] == v for q, v in k.items())]                         # noqa: E731
    ms_ = lambda v, k="err": f"{np.mean([r[k] for r in v]):.3f} ± {np.std([r[k] for r in v], ddof=1):.3f}"   # noqa: E731
    L = ["### diagonal links (mean ± sd over five noise realizations)", "", "| model | grid | n | geometric | unit | unit + diagonal | geometric + diagonal | boundary geo/unit/unit+d/geo+d | reached target (u+d, g+d) |", "|---|---|---|---|---|---|---|---|---|"]
    for m in ("step", "basin", "blob", "arch", "emb"):
        for mesh in ("r1_eq", "r2_eq", "r1", "r2") + (("r1_free",) if m == "emb" else ()):
            a, b = sel(group="diag", model=m, mesh=mesh, case="unitdiag"), sel(group="diag", model=m, mesh=mesh, case="geodiag")
            if len(a) < 5 or len(b) < 5:
                continue
            q = {w: [r for r in ref if (r["model"], r["mesh"], r["variant"], r["weights"]) == (m, mesh, "base", w)] for w in ("geo", "unit")}
            hit = lambda v: sum(r["rms"] <= r["target"] for r in v)                                   # noqa: E731
            for key, lab in (("err", m),) + ((("err_layer", "emb, layer"),) if m == "emb" else ()):
                L.append(f"| {lab} | {mesh} | {a[0]['n']} | {ms_(q['geo'], key)} | {ms_(q['unit'], key)} | {ms_(a, key)} | {ms_(b, key)} | "
                         + " / ".join(f"{np.mean([r['err_edge'] for r in v]):.3f}" for v in (q["geo"], q["unit"], a, b)) + f" | {hit(a)}, {hit(b)} |")
    L += ["", "### noise and arrays", "", "| model | case | Voronoi | Triangular | Rect. (1/spacing) | target % | reached | median / max sigma % |", "|---|---|---|---|---|---|---|---|"]
    for m in ("step", "blob"):
        for c in ("n1", "n5", "kmed", "kerr", "wenner", "schlum", "dipole"):
            v = [sel(group="noise", model=m, mesh=k, case=c) for k in ("v", "t_eq", "r1_eq")]
            if min(map(len, v)) == 5:
                al = sum(v, [])
                L.append(f"| {m} | {c} | " + " | ".join(ms_(x) for x in v) + f" | {np.mean([r['target'] for r in al]):.2f} | {sum(r['rms'] <= r['target'] for r in al)}/15 | {100 * al[0]['sigma_med']:.1f} / {100 * al[0]['sigma_max']:.1f} |")
    R = {(r["model"], r["mesh"]): r for r in sel(group="rand")}
    L += ["", "### random models (paired)", "", "| comparison | n | Voronoi mean | other mean | mean difference % (95% bootstrap) | Voronoi lower in | Wilcoxon p |", "|---|---|---|---|---|---|---|"]
    rng = np.random.default_rng(0)
    for a, b in (("v", "t_eq"), ("v", "r1_eq"), ("t_eq", "r1_eq"), ("v", "t"), ("v", "r1"), ("t", "r1")):
        for key in ("err", "err_edge"):
            k = [m for m in sorted({x for x, _ in R}) if (m, a) in R and (m, b) in R]
            if len(k) < 10:
                continue
            x, y = (np.array([R[m, q][key] for m in k]) for q in (a, b))
            d = 100 * np.log(x / y)
            bs = np.percentile([rng.choice(d, len(d)).mean() for _ in range(5000)], [2.5, 97.5])
            L.append(f"| {key}: {a} - {b} | {len(k)} | {x.mean():.3f} | {y.mean():.3f} | {d.mean():+.1f} ({bs[0]:+.1f}, {bs[1]:+.1f}); sd {d.std(ddof=1):.1f} | {(x < y).sum()} | {wilcoxon(d).pvalue:.2g} |")
    hit = sel(group="rand")
    if hit:
        L.append(f"\nreached target {sum(r['rms'] <= r['target'] for r in hit)}/{len(hit)}")
    L += ["", "### generator positions (10 jittered meshes, one noise realization)", "", "| model | scheme | n | error mean ± sd | min–max |", "|---|---|---|---|---|"]
    for m in ("step", "blob"):
        for mesh in ("v", "t"):
            v = sel(group="seedpos", model=m, mesh=mesh)
            if len(v) > 2:
                e = [r["err"] for r in v]
                L.append(f"| {m} | {mesh} | {min(r['n'] for r in v)}–{max(r['n'] for r in v)} | {ms_(v)} | {min(e):.3f}–{max(e):.3f} |")
    L += ["", "### node at the cell centre", "", "| model | case | n | forward nodes | error | roughness | time s |", "|---|---|---|---|---|---|---|"]
    for m in ("step", "blob"):
        for c in ("without", "with"):
            v = sel(group="centre", model=m, case=c)
            if len(v) == 5:
                L.append(f"| {m} | {c} | {v[0]['n']} | {v[0]['fwd_node']} | {ms_(v)} | {np.mean([r['rough'] for r in v]):.2f} | {np.mean([r['t'] for r in v]):.0f} |")
    (out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["run", "report"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--groups", nargs="+", default=list(GROUPS))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    if a.what == "run":
        sys.exit(1 if run(a.base, a.out, a.groups, a.workers, a.limit) else 0)
    report(a.base, a.out)
