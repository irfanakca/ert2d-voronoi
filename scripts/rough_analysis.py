"""Equal-unknowns comparison inverted to the noise level, with roughness analysis.

Models: two-block, checkerboard, geological (undulating basement + overburden + blocks).
Schemes: voronoi / triangle / rect at the same number of unknowns, plus two variants of
the Voronoi smoothness operator on the SAME mesh (edge-length weights; unweighted
neighbour mean) to isolate the effect of the neighbour weighting.
Every inversion runs until RMS <= noise level (max 40 iterations).

Metrics (common regular grid of the data region, see fair.py): recovery error, RMS
gradient of log10(rho) (roughness), and roughness / deviation from the truth inside the
true-homogeneous zones (spurious structure).

    python scripts/rough_analysis.py --out ../../results_v10/rough
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("ERT_PADDING", "prolong")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import scipy.sparse as sp

SEEDS = (42, 1, 2, 3, 4)
MODELS = {"shallow_blocks": 0.03, "checkerboard": 0.02}
KINDS = ("voronoi_fv", "triangle", "rect", "rect_metric")      # run with ERT_REG=energy (one functional for all)
TARGET_N = 432


def _setup(model, seed):
    from synthetic_truth import DEFAULT_GEOMETRY, get_true_model, synthesize
    from checkerboard_test import checkerboard_rho
    from geo_model_test import synth_data, true_rho
    from ert2d.io.dat_reader import read_dat
    g = read_dat(DEFAULT_GEOMETRY)
    noise = MODELS[model]
    fn = get_true_model(model) if model != "checkerboard" else checkerboard_rho(6.0, float(os.environ.get("ERT_CB_TILEZ", 3.0)), bg=100.0, contrast=2.0)
    sh = float(os.environ.get("ERT_MODEL_SHIFT", 0.0))            # lateral shift of the true model (grid-alignment test)
    if sh and model == "checkerboard":
        f0 = fn
        fn = lambda x, z: f0(np.asarray(x, float) - sh, z)       # noqa: E731
    sv, rho_fn, _ = synthesize(g, fn, noise=noise, seed=seed)
    return g, sv, rho_fn


def _C(pm, kind):
    from ert2d.inversion.regularization import grid_laplacian, voronoi_smoothness
    if kind == "rect":
        return grid_laplacian(pm.n_rows, pm.n_cols)
    if kind == "rect_metric":
        return voronoi_smoothness(pm.cell_polys, edge_only=True)
    if kind == "voronoi_fv":
        from ert2d.inversion.regularization import voronoi_fv_smoothness
        return voronoi_fv_smoothness(pm.cell_polys, pm.seeds)
    C = voronoi_smoothness(pm.cell_polys, edge_only=(kind == "triangle"))
    if kind == "voronoi_mean":                       # same neighbour set, equal weights
        A = (abs(C) > 1e-12).astype(float).tolil()
        A.setdiag(0)
        A = A.tocsr()
        deg = np.asarray(A.sum(1)).ravel()
        D = sp.diags(1.0 / np.maximum(deg, 1))
        return (sp.identity(A.shape[0]) - D @ A).tocsr()
    return C


def task(args):
    model, seed = args
    from fair import grid_field, roughness_metrics, tuned_builder
    from ert2d.inversion import invert
    from ert2d.mesh import build_param_mesh  # noqa: F401
    g, sv, rho_fn = _setup(model, seed)
    build, _ = tuned_builder(g, TARGET_N)
    out = []
    pm_v = None
    for kind in KINDS:
        base = "voronoi" if kind.startswith("voronoi") else ("rect" if kind.startswith("rect") else kind)
        pm = pm_v if (kind.startswith("voronoi") and pm_v is not None) else build(sv, base)
        if base == "voronoi":
            pm_v = pm
        if kind == "rect_metric":
            pm.kind = "rect_metric"          # non-symmetric operator -> ||Cm||^2 form in invert()
        C = _C(pm, kind)
        t0 = time.perf_counter()
        res = invert(sv, pm, max_iter=40, tol=0.0, target_rms=100 * MODELS[model], C=C)
        t = time.perf_counter() - t0
        xs, zs, F, ok = grid_field(pm, res.rho_cell, sv)
        X, Z = np.meshgrid(xs, zs)
        T = np.log10(rho_fn(X, Z))
        err = float(np.sqrt(np.nanmean((F - T) ** 2)))
        rm = roughness_metrics(xs, zs, F, rho_fn)
        nnb = float((np.asarray((abs(C) > 1e-12).sum(1)).ravel() - 1).mean())
        out.append(dict(model=model, seed=seed, kind=kind, n=int(pm.n_param), rms=float(res.misfit),
                        iters=len(res.history), err=err, nnb=nnb, t_inv=t, **rm))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = [(m, s) for m in MODELS for s in SEEDS]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        rows = [r for part in ex.map(task, jobs) for r in part]
    print(f"done in {time.time() - t0:.0f} s", flush=True)
    json.dump(rows, open(a.out / "rough.json", "w"), indent=1)
    for m in MODELS:
        print(f"== {m} (noise {MODELS[m]:.0%}, target RMS {100 * MODELS[m]:.0f}%)")
        for k in KINDS:
            sel = [r for r in rows if r["model"] == m and r["kind"] == k]
            f = lambda key: (np.mean([r[key] for r in sel]), np.std([r[key] for r in sel], ddof=1))   # noqa: E731
            e, rg, rh, dh = f("err"), f("rough_all"), f("rough_homog"), f("dev_homog")
            print(f"  {k:13s} n={sel[0]['n']:4d} nnb {sel[0]['nnb']:.1f} RMS {f('rms')[0]:.2f} it {f('iters')[0]:4.1f} | err {e[0]:.4f}±{e[1]:.4f} "
                  f"| rough {rg[0]:.3f} (true {sel[0]['rough_true']:.3f}) | homog: rough {rh[0]:.3f} dev {dh[0]:.4f}")


if __name__ == "__main__":
    main()
