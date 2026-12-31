"""All synthetic tables of the article (Tables 1-3, S1-S3) from one set of inversions.

Every inversion is one job with its own result file, so an interrupted run continues where it stopped and an
inversion that appears in several tables (e.g. the uniform Voronoi mesh of Tables 1 and 3) is run once.

Settings common to all: 2.5D solver, at most 10 iterations, stop at the noise level, no bounds on the resistivity,
geometric smoothing weights w_ij = L_ij / d_ij for every scheme.  Rectangular grids are also run with unit weights
(five-point Laplacian), reported separately.

    python scripts/paper_tables.py run    --out DIR [--workers 8] [--seeds 42 1 2 3 4] [--only TEXT]
    python scripts/paper_tables.py status --out DIR
    python scripts/paper_tables.py tables --out DIR        -> DIR/tables.md, DIR/rows.json
"""
from __future__ import annotations

import argparse
import ctypes
import dataclasses
import json
import os
import pickle
import sys
import time
from ctypes import wintypes
from pathlib import Path

os.environ.update(ERT_PADDING="prolong", ERT_REG="energy", ERT_CORE_RULE="intersect", ERT_FORWARD="25d")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

import model_suite as ms

SEEDS = (42, 1, 2, 3, 4)
SUITE = ("step", "basin", "blob", "arch", "emb")
MAX_ITER = 10
CB = {"cb3": (3.0, 0.0), "cb3s": (3.0, 0.37), "cb2": (2.0, 0.0), "cb2s": (2.0, 0.37)}   # tile height, lateral shift
CB_NOISE = 0.02
CB_GEOM = ms.SAMPLE / "synthetic_dd.dat"

# mesh name -> scheme
SUITE_MESHES = {"v": "voronoi", "t_eq": "triangle", "t": "triangle", "r1_eq": "rect", "r2_eq": "rect", "r1": "rect", "r2": "rect"}
EMB_MESHES = {"v_free": "voronoi", "t_free": "triangle", "r1_free": "rect"}
CB_MESHES = {"coarse": {"c_v": "voronoi", "c_t": "triangle", "c_r": "rect"}, "fine": {"f_v": "voronoi", "f_t": "triangle", "f_r": "rect"}}


def job_list(seeds):
    """(model, mesh, variant, weights, seed); variant: base | weights | aligned | shifted."""
    jobs = []
    for s in seeds:
        for m in SUITE:
            meshes = dict(SUITE_MESHES, **(EMB_MESHES if m == "emb" else {}))
            for mesh, scheme in meshes.items():
                jobs.append((m, mesh, "base", "geo", s))
                if scheme == "rect":
                    jobs.append((m, mesh, "base", "unit", s))
            for mesh in ("v", "t", "r1", "r2"):
                for variant in ("weights", "aligned", "shifted"):
                    if not (variant == "aligned" and mesh[0] == "r"):
                        jobs.append((m, mesh, variant, "geo", s))
        for m in CB:
            for regime, meshes in CB_MESHES.items():
                if regime == "coarse" and m.startswith("cb2"):
                    continue
                for mesh, scheme in meshes.items():
                    jobs.append((m, mesh, "base", "geo", s))
                    if scheme == "rect":
                        jobs.append((m, mesh, "base", "unit", s))
    return jobs


def job_file(out, job):
    return out / "jobs" / ("{}_{}_{}_{}_{}.pkl".format(*job))


def geometry(model):
    from ert2d.io.dat_reader import read_dat
    return read_dat(str(CB_GEOM if model in CB else ms.geometry_file(ms.SPECS[model]())))


def cb_rho(model):
    from checkerboard_test import checkerboard_rho
    tile, shift = CB[model]
    f = checkerboard_rho(6.0, tile, bg=100.0, contrast=2.0)
    return lambda x, z: f(np.asarray(x, float) - shift, z)


# ------------------------------------------------------------------------------------ preparation (once per model)
def prepare(args):
    """Noise-free data and tuned mesh settings of one model."""
    out, model = Path(args[0]), args[1]
    f = out / "prep" / f"{model}.pkl"
    if f.exists():
        return model
    g = geometry(model)
    if model in CB:
        from fair import tuned_builder
        from dense_compare import H_GRAD, WING
        from synthetic_truth import forward_true_rhoa
        from ert2d.mesh import build_param_mesh
        from ert2d.mesh.parameterize import rect_parameterization
        rhoa = forward_true_rhoa(g, cb_rho(model))
        cfg = tuned_builder(g, 432)[1] if not model.startswith("cb2") else None
        kw = dict(wing=WING, h_grad=H_GRAD, padding="prolong")
        target = ms.core_n(build_param_mesh(g, kind="voronoi", surface_h=g.spacing / 4.0, **kw), g)
        ds = np.exp(np.linspace(np.log(0.8), np.log(24.0), 60))
        n = [ms.core_n(build_param_mesh(g, kind="triangle", surface_h=g.spacing / d, **kw), g) for d in ds]
        lfs = np.round(np.arange(1.0, 2.0, 0.005), 4)
        r = [ms.core_n(rect_parameterization(g, blocks_per_spacing=2, layer_factor=float(q)), g) for q in lfs]
        tune = dict(coarse=cfg, fine=dict(t=float(ds[np.argmin(np.abs(np.array(n) - target))]), r=float(lfs[np.argmin(np.abs(np.array(r) - target))])))
    else:
        spec = ms.SPECS[model]()
        rhoa = ms.synth_data(g, spec, [])[1]
        tune = tune_equal(g, spec)
    f.parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(dict(rhoa=np.asarray(rhoa, float), tune=tune), open(f, "wb"))
    return model


def tune_equal(sv, spec):
    """Settings of model_suite.build_equal (same search), without rebuilding them for every noise realization."""
    from ert2d.mesh import build_param_mesh
    from ert2d.mesh.parameterize import rect_parameterization
    target = ms.core_n(build_param_mesh(sv, kind="voronoi", wing=3.0, h_grad=1.15, surface_h=sv.spacing / spec["div"], padding="prolong"), sv)
    best = None
    for hg in (1.15, 1.3, 1.5):
        for d in np.exp(np.linspace(np.log(0.12), np.log(24.0), 100)):
            n = ms.core_n(build_param_mesh(sv, kind="triangle", surface_h=sv.spacing / d, wing=3.0, h_grad=hg, padding="prolong"), sv)
            if best is None or abs(n - target) < abs(best[0] - target) - 2:
                best = (n, hg, float(d))
    tune = dict(t_eq=best[1:])
    for bps in (1, 2):
        bl = None
        for lf in np.round(np.arange(1.0, 2.5, 0.005), 4):
            n = ms.core_n(rect_parameterization(sv, blocks_per_spacing=bps, layer_factor=float(lf)), sv)
            if bl is None or abs(n - target) < abs(bl[0] - target):
                bl = (n, float(lf))
        tune[f"r{bps}_eq"] = bl[1]
    return tune


# ------------------------------------------------------------------------------------ one inversion
def build(model, mesh, variant, sv, tune, spec):
    from ert2d.mesh import build_param_mesh
    from ert2d.mesh.parameterize import prolong_padding, rect_parameterization
    sp = float(sv.spacing)

    def cells(kind, h, grad=1.15, **kw):
        return build_param_mesh(sv, kind=kind, wing=3.0, h_grad=grad, surface_h=h, padding="prolong", **kw)

    def grid(bps, lf):
        return prolong_padding(rect_parameterization(sv, blocks_per_spacing=bps, layer_factor=lf), sv)

    if model in CB:
        if mesh[0] == "c":
            c = tune["coarse"][{"c_v": "voronoi", "c_t": "triangle", "c_r": "rect"}[mesh]]
            if mesh == "c_r":
                return grid(2, c["layer_factor"]), None
            return build_param_mesh(sv, kind="voronoi" if mesh == "c_v" else "triangle", surface_div=2, h_grad=1.25,
                                    surface_h=sp / c["d"], padding="prolong"), None
        if mesh == "f_r":
            return grid(2, tune["fine"]["r"]), None
        return (cells("voronoi", sp / 4.0) if mesh == "f_v" else cells("triangle", sp / tune["fine"]["t"])), None

    barrier, extra = None, {}
    if variant != "base":
        from shapely import affinity
        from prior_boundary import known_boundary, mirrored_points
        barrier = known_boundary(spec, sv)
        if variant == "shifted":
            barrier = affinity.translate(barrier, 0.5 * sp, -0.4 * sp)
        if variant != "weights" and mesh[0] != "r":
            extra = dict(extra_points=mirrored_points(barrier, sp), smooth_iters=0)
    h = sp / spec["div"]
    pm = {"v": lambda: cells("voronoi", h, **extra), "t": lambda: cells("triangle", h, **extra),
          "t_eq": lambda: cells("triangle", sp / tune["t_eq"][1], tune["t_eq"][0]),
          "r1": lambda: grid(1, 1.15), "r2": lambda: grid(2, 1.15),
          "r1_eq": lambda: grid(1, tune["r1_eq"]), "r2_eq": lambda: grid(2, tune["r2_eq"]),
          "v_free": lambda: cells("voronoi", sp / 1.8), "t_free": lambda: cells("triangle", sp / 1.8),
          "r1_free": lambda: grid(1, 1.3)}[mesh]()
    return pm, barrier


def peak_memory_mb():
    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [(n, ctypes.c_size_t) for n in (
            "PeakWorkingSetSize", "WorkingSetSize", "a", "b", "c", "d", "PagefileUsage", "PeakPagefileUsage")]
    k = ctypes.WinDLL("kernel32")
    k.GetCurrentProcess.restype = wintypes.HANDLE
    k.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    c = Counters()
    c.cb = ctypes.sizeof(c)
    return c.PeakWorkingSetSize / 2 ** 20 if k.K32GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(c), c.cb) else float("nan")


def run_job(args):
    out, job, data_weights = Path(args[0]), args[1], args[2]
    model, mesh, variant, weights, seed = job
    from synthetic_truth import add_noise
    from ert2d.inversion import invert
    from ert2d.inversion.regularization import fv_energy_laplacian, grid_laplacian
    from ert2d.viz.sections import flatten_cell_polys
    prep = pickle.load(open(out / "prep" / f"{model}.pkl", "rb"))
    g = geometry(model)
    spec = None if model in CB else ms.SPECS[model]()
    noise = CB_NOISE if spec is None else spec["noise"]
    sv = dataclasses.replace(g, rhoa=add_noise(prep["rhoa"], noise, np.random.default_rng(seed)))
    sv.__post_init__()
    pm, barrier = build(model, mesh, variant, sv, prep["tune"], spec)
    if weights == "unit":
        C = grid_laplacian(pm.n_rows, pm.n_cols)
    else:
        C = fv_energy_laplacian(pm.cell_polys, pm.seeds if pm.kind == "voronoi" else None, barrier=barrier,
                                barrier_weight=0.1 if barrier is not None else 1.0)
    m0, t0 = peak_memory_mb(), time.perf_counter()
    res = invert(sv, pm, C=C, roughness_form="C", max_iter=MAX_ITER, tol=0.0, target_rms=100.0 * noise,
                 rho_bound_factor=np.inf, data_weights=data_weights)
    t = time.perf_counter() - t0
    row = dict(data_weights=data_weights, rms_unweighted=float(100 * np.sqrt(np.mean((np.log(sv.rhoa) - np.log(res.rhoa_calc)) ** 2))),
model=model, mesh=mesh, variant=variant, weights=weights, seed=seed, n=ms.core_n(pm, sv), n_elem=int(pm.n_tris),
               n_node=int(pm.n_nodes), fwd_node=int(res.space.n), fwd_elem=int(res.space.tris.shape[1]), rms=float(res.misfit),
               iters=len(res.history), t=t, mem_mb=peak_memory_mb(), mem0_mb=m0, rho_min=float(res.rho_cell.min()), rho_max=float(res.rho_cell.max()))
    if spec is None:
        from fair import grid_field
        xs, zs, F, _ = grid_field(pm, res.rho_cell, sv)
        X, Z = np.meshgrid(xs, zs)
        row["err"] = float(np.sqrt(np.nanmean((F - np.log10(cb_rho(model)(X, Z))) ** 2)))
    else:
        row.update(ms.evaluate(spec, sv, pm, res.rho_cell))
        if model == "emb":
            from embedded_model_test import interface_z
            from fair import grid_field
            xs, zs, F, _ = grid_field(pm, res.rho_cell, sv, dx=0.25 * sv.spacing, dz=0.1 * sv.spacing)
            X, Z = np.meshgrid(xs, zs)
            D, lay = F - ms.true_log10(spec, X, Z), Z > interface_z(X)
            row.update(err_layer=float(np.sqrt(np.nanmean(D[lay] ** 2))), err_base=float(np.sqrt(np.nanmean(D[~lay] ** 2))))
    pv, ci = flatten_cell_polys(pm.cell_polys)
    rec = dict(row=row, poly_verts=pv, cell_idx=ci, rho_cell=np.asarray(res.rho_cell, float), rhoa_calc=np.asarray(res.rhoa_calc, float),
               history=[(h.lam, h.misfit_before, h.misfit_after) for h in res.history])
    f = job_file(out, job)
    tmp = f.with_suffix(".tmp")
    pickle.dump(rec, open(tmp, "wb"))
    os.replace(tmp, f)
    return row


def run(out, seeds, workers, only, data_weights):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    (out / "jobs").mkdir(parents=True, exist_ok=True)
    old = next((out / "jobs").glob("*.pkl"), None)
    if old and pickle.load(open(old, "rb"))["row"].get("data_weights", "median") != data_weights:
        sys.exit(f"{out} holds results with other data weights; use another folder")
    ms.write_all_geometries([m for m in SUITE])
    jobs = [j for j in job_list(seeds) if (not only or only in "_".join(map(str, j)))]
    todo = [j for j in jobs if not job_file(out, j).exists()]
    print(f"{len(jobs)} jobs, {len(todo)} to run", flush=True)
    t0, bad = time.time(), 0
    with ProcessPoolExecutor(workers) as ex:
        for m in ex.map(prepare, [(str(out), m) for m in dict.fromkeys(j[0] for j in todo)]):
            print("prepared", m, "%.0f s" % (time.time() - t0), flush=True)
    with ProcessPoolExecutor(workers, max_tasks_per_child=1) as ex:            # one process per job: its peak memory is its own
        fut = {ex.submit(run_job, (str(out), j, data_weights)): j for j in todo}
        for k, f in enumerate(as_completed(fut), 1):
            try:
                r = f.result()
                print(f"{k}/{len(todo)} {time.time() - t0:.0f}s {'_'.join(map(str, fut[f]))} n {r['n']} rms {r['rms']:.2f} it {r['iters']} "
                      f"err {r['err']:.4f} t {r['t']:.0f}s mem {r['mem_mb']:.0f} MB", flush=True)
            except Exception as e:                                              # noqa: BLE001
                bad += 1
                print(f"{k}/{len(todo)} FAILED {fut[f]}: {e!r}", flush=True)
    print(f"finished, {bad} failed, {time.time() - t0:.0f} s", flush=True)


# ------------------------------------------------------------------------------------ tables
TITLE = {"step": "stepped basement, vertical contact", "basin": "inclined interfaces", "blob": "irregular bodies",
         "arch": "wall, chamber, pipe", "emb": "embedded bodies"}


def tables(out):
    rows = [pickle.load(open(f, "rb"))["row"] for f in sorted((out / "jobs").glob("*.pkl"))]
    json.dump(rows, open(out / "rows.json", "w"), indent=1)

    def sel(model, mesh, variant="base", weights="geo"):
        return [r for r in rows if (r["model"], r["mesh"], r["variant"], r["weights"]) == (model, mesh, variant, weights)]

    def mean(s, key, fmt="{:.3f}"):
        return fmt.format(np.mean([r[key] for r in s])) if s else "–"

    def pm(s, key, fmt="{:.3f}"):
        return f"{mean(s, key, fmt)} ± {fmt.format(np.std([r[key] for r in s], ddof=1))}" if len(s) > 1 else mean(s, key, fmt)

    L = []

    def table(title, head, body):
        L.extend(["", f"### {title}", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)])
        L.extend("| " + " | ".join(str(c) for c in r) + " |" for r in body)

    schemes = [("Voronoi", "v", "v", "geo"), ("Triangular", "t_eq", "t", "geo"), ("Rect. (1/spacing)", "r1_eq", "r1", "geo"),
               ("Rect. (2/spacing)", "r2_eq", "r2", "geo"), ("Rect. (1/spacing), unit weights", "r1_eq", "r1", "unit"),
               ("Rect. (2/spacing), unit weights", "r2_eq", "r2", "unit")]
    body = []
    for m in ("step", "basin", "blob", "arch"):
        for name, eq, nat, w in schemes:
            a, b = sel(m, eq, weights=w), sel(m, nat, weights=w)
            body.append([TITLE[m] if name == "Voronoi" else "", name] + [x for s in (a, b) for x in (
                mean(s, "n", "{:.0f}"), pm(s, "err"), mean(s, "err_edge"), mean(s, "rms", "{:.2f}"), mean(s, "t", "{:.0f}"))])
    table("Table S1 (two models in Figure 7i, j)", ["model", "scheme"] + [f"{q} ({c})" for c in ("equal", "natural") for q in ("n", "error", "boundary", "RMS %", "time s")], body)

    body = []
    for ver, items in (("equal", [("Voronoi", "v", "geo"), ("Triangular", "t_eq", "geo"), ("Rect. (1/spacing)", "r1_eq", "geo"), ("Rect. (1/spacing), unit weights", "r1_eq", "unit")]),
                       ("free", [("Voronoi", "v_free", "geo"), ("Triangular", "t_free", "geo"), ("Rect. (1/spacing)", "r1_free", "geo"), ("Rect. (1/spacing), unit weights", "r1_free", "unit")])):
        for name, mesh, w in items:
            s = sel("emb", mesh, weights=w)
            body.append([ver, name, mean(s, "n", "{:.0f}"), pm(s, "err_layer"), pm(s, "err"), f"{mean(s, 'obj_rectangle', '{:.0f}')} / {mean(s, 'obj_circle', '{:.0f}')}",
                         mean(s, "rho_max", "{:.0f}"), mean(s, "rms", "{:.2f}"), mean(s, "t", "{:.0f}"), mean(s, "fwd_node", "{:.0f}"), mean(s, "mem_mb", "{:.0f}")])
    table("Table 1", ["version", "scheme", "unknowns", "error, layer", "error, total", "body min / max", "max rho", "RMS %", "time s", "forward nodes", "peak memory MB"], body)

    body = []
    for m in SUITE:
        for name, v in (("no prior", "base"), ("weights", "weights"), ("aligned cells + weights", "aligned"), ("displaced boundary", "shifted")):
            c = []
            for mesh in ("v", "t", "r1", "r2"):
                s = sel(m, mesh, v)
                c.append(f"{mean(s, 'err')} ({mean(s, 'n', '{:.0f}')})" if s else "–")
            body.append([TITLE[m] if v == "base" else "", name] + c)
    table("Table 2 / S2", ["model", "variant", "Voronoi", "Triangular", "Rect. (1/spacing)", "Rect. (2/spacing)"], body)

    body = []
    for tile, m0 in (("3 m", "cb3"), ("2 m", "cb2")):
        for regime, p in (("coarse", "c"), ("fine", "f")):
            for al, m in (("aligned", m0), ("shifted", m0 + "s")):
                v, t, r, u = sel(m, p + "_v"), sel(m, p + "_t"), sel(m, p + "_r"), sel(m, p + "_r", weights="unit")
                if v:
                    d = lambda q: "{:+.1f}".format(100 * (np.mean([x["err"] for x in v]) / np.mean([x["err"] for x in q]) - 1)) if q else "–"  # noqa: E731
                    body.append([tile, regime, al, mean(v, "n", "{:.0f}") + "/" + mean(t, "n", "{:.0f}") + "/" + mean(r, "n", "{:.0f}"), pm(v, "err"), pm(t, "err"), pm(r, "err"), pm(u, "err"), d(r), d(u)])
    table("Table S3", ["tile", "regime", "alignment", "n V/T/R", "Voronoi", "Triangular", "Rect. (2/spacing)", "Rect. unit weights", "V vs R %", "V vs R unit %"], body)

    miss = [r for r in rows if r["rms"] > 100.0 * (CB_NOISE if r["model"] in CB else 0.03) + 1e-9]
    table("Inversions that did not reach the target misfit", ["model", "mesh", "variant", "weights", "seed", "RMS %", "iterations"],
          [[r[k] if k != "rms" else f"{r[k]:.2f}" for k in ("model", "mesh", "variant", "weights", "seed", "rms", "iters")] for r in miss])
    L += ["", f"{len(rows)} inversions; most iterations {max(r['iters'] for r in rows)}."]
    (out / "tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["run", "status", "tables"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--only", default="")
    ap.add_argument("--data-weights", choices=["median", "none"], default="median")
    a = ap.parse_args()
    if a.what == "run":
        run(a.out, a.seeds, a.workers, a.only, a.data_weights)
    elif a.what == "status":
        jobs = job_list(a.seeds)
        print(sum(job_file(a.out, j).exists() for j in jobs), "of", len(jobs), "done")
    else:
        tables(a.out)


if __name__ == "__main__":
    main()
