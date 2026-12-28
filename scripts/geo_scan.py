"""Does the ranking on the geological model depend on the mesh settings of each scheme?

At a fixed number of unknowns, scan the free mesh parameters of every scheme
(voronoi/triangle: depth-grading rate h_grad; rect: columns per electrode spacing)
and invert to the noise level.  Prints error / RMS / iterations per setting.

    python scripts/geo_scan.py --target 432 --seeds 42 1
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from geo_model_test import synth_data, true_rho                     # noqa: E402
from fair import grid_error                                          # noqa: E402
from ert2d.inversion import invert                                   # noqa: E402
from ert2d.io.dat_reader import read_dat                             # noqa: E402
from ert2d.mesh import build_param_mesh, core_region_mask            # noqa: E402
from ert2d.mesh.parameterize import prolong_padding, rect_parameterization  # noqa: E402
from synthetic_truth import DEFAULT_GEOMETRY                         # noqa: E402


def core(pm, sv):
    return int(core_region_mask(pm, sv).sum())


def tune_tri(sv, kind, hg, target, **kw):
    best = None
    for d in np.exp(np.linspace(np.log(0.4), np.log(12), 40)):
        pm = build_param_mesh(sv, kind=kind, surface_div=2, h_grad=hg, surface_h=sv.spacing / d, **kw)
        n = core(pm, sv)
        if best is None or abs(n - target) < abs(best[0] - target):
            best = (n, d)
    for d in np.linspace(best[1] * 0.92, best[1] * 1.08, 15):
        pm = build_param_mesh(sv, kind=kind, surface_div=2, h_grad=hg, surface_h=sv.spacing / d, **kw)
        n = core(pm, sv)
        if abs(n - target) < abs(best[0] - target):
            best = (n, d)
    return best[1]


def tune_rect(sv, sd, target):
    best = None
    for lf in np.round(np.arange(1.02, 3.5, 0.01), 3):
        pm = rect_parameterization(sv, blocks_per_spacing=sd, layer_factor=float(lf))
        n = pm.n_param
        if best is None or abs(n - target) < abs(best[0] - target):
            best = (n, float(lf))
    return best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=432)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 1])
    ap.add_argument("--noise", type=float, default=0.03)
    a = ap.parse_args()
    geometry = read_dat(DEFAULT_GEOMETRY)
    surveys, _ = synth_data(geometry, a.seeds, a.noise)
    configs = []
    for kind in ("voronoi", "triangle"):
        for hg in (1.1, 1.25, 1.5, 1.8):
            configs.append((kind, f"h_grad={hg}", ("tri", kind, hg)))
    for sd in (1, 2, 3):
        configs.append(("rect", f"{sd} col/spacing", ("rect", sd)))
    for kind, label, spec in configs:
        if spec[0] == "tri":
            d = tune_tri(geometry, spec[1], spec[2], a.target)
            mk = lambda sv: build_param_mesh(sv, kind=spec[1], surface_div=2, h_grad=spec[2],     # noqa: E731
                                             surface_h=sv.spacing / d, padding="prolong")
        else:
            lf = tune_rect(geometry, spec[1], a.target)
            mk = lambda sv: prolong_padding(rect_parameterization(sv, blocks_per_spacing=spec[1],   # noqa: E731
                                                                  layer_factor=lf), sv)
        errs, rms, its, ns = [], [], [], []
        for sv in surveys:
            pm = mk(sv)
            res = invert(sv, pm, max_iter=40, tol=0.0, target_rms=100 * a.noise)
            errs.append(grid_error(pm, res.rho_cell, true_rho, sv)); rms.append(res.misfit)
            its.append(len(res.history)); ns.append(pm.n_param)
        print(f"{kind:9s} {label:16s} n={ns[0]:4d}  err {np.mean(errs):.4f}  RMS {np.mean(rms):.2f}  iters {np.mean(its):.0f}", flush=True)


if __name__ == "__main__":
    main()
