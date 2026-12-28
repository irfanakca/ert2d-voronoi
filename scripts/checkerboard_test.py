"""Checkerboard resolution test - the standard alternating-sign-anomaly
diagnostic for how well an inversion recovers a fixed spatial pattern as a
function of depth.

Generates ONE checkerboard true-resistivity pattern, forward-models it with
ONE noise draw (mirroring ``synthetic_recovery.py``'s shared-dataset
guarantee - see the ``id(survey)`` check below), and inverts that SAME
dataset with all three model discretizations in one run, producing a single
combined figure: true model (row 1), then rect / triangle / voronoi
recovered sections (rows 2-4), each paired with its measured-vs-calculated
data crossplot.

    python scripts/checkerboard_test.py sample_data/synthetic_ws.dat
    python scripts/checkerboard_test.py sample_data/synthetic_ws.dat --kinds voronoi rect
    python scripts/checkerboard_test.py --replot-from results_v3/checkerboard/checkerboard_synthetic_ws.npz

Writes ``checkerboard_<stem>.png`` and a matching ``.npz``/``.json`` cache.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))       # sibling scripts/ modules

from ert2d.inversion import invert                              # noqa: E402
from ert2d.io.dat_reader import read_dat                        # noqa: E402
from ert2d.mesh import KINDS, build_param_mesh, core_region_mask  # noqa: E402
from synthetic_truth import DEFAULT_GEOMETRY, synthesize         # noqa: E402

# Fixed top-to-bottom row order for the combined figure, regardless of the
# order --kinds was given in on the CLI (rows present are whichever of these
# were actually run).
ROW_ORDER = ["rect", "triangle", "voronoi"]
DEPTH_EXAGGERATION = 3.0  # see ert2d/viz/sections.py::model_section docstring


def checkerboard_rho(cell_x: float, cell_z: float, *, bg: float = 100.0,
                     contrast: float = 2.0, x0: float = 0.0, z0: float = 0.0):
    """Alternating-sign-in-log rho(x, z): each ``cell_x`` x ``cell_z`` tile
    (from origin ``(x0, z0)``) is ``bg * contrast`` or ``bg / contrast``
    depending on the parity of its ``(ix, iz)`` tile index."""
    def rho(x, z):
        ix = np.floor((np.asarray(x, float) - x0) / cell_x).astype(int)
        iz = np.floor((np.asarray(z, float) - z0) / cell_z).astype(int)
        sign = np.where((ix + iz) % 2 == 0, 1.0, -1.0)
        return bg * contrast ** sign
    return rho


def _cell_centroids(pm):
    cent = pm.p2[:, pm.t2].mean(axis=1)             # (2, M) FEM element centroids
    cx = np.array([cent[0, e].mean() for e in pm.cell_elements])
    cz = np.array([cent[1, e].mean() for e in pm.cell_elements])
    return cx, cz


def recovery_by_depth(pm, rho_cell: np.ndarray, rho_fn, bg: float, *, n_bins: int = 7):
    """Per depth-band: correlation and log-amplitude-ratio (recovered/true)
    of the checkerboard pattern - a simple, standard recovery-amplitude
    diagnostic (Oldenburg & Li style checkerboard test). Printed to the
    console as a diagnostic table; NOT plotted (the recovery-amplitude-vs-
    depth figure panel from a prior round was dropped per author feedback)."""
    cx, cz = _cell_centroids(pm)
    true_cell = rho_fn(cx, cz)
    log_true = np.log(true_cell / bg)
    log_rec = np.log(rho_cell / bg)

    depth = -cz
    edges = np.linspace(0.0, depth.max() * 1.001, n_bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (depth >= lo) & (depth < hi)
        if m.sum() < 3 or np.std(log_true[m]) < 1e-9:
            rows.append((0.5 * (lo + hi), int(m.sum()), np.nan, np.nan))
            continue
        amp_ratio = float(np.std(log_rec[m]) / np.std(log_true[m]))
        corr = float(np.corrcoef(log_true[m], log_rec[m])[0, 1])
        rows.append((0.5 * (lo + hi), int(m.sum()), amp_ratio, corr))
    return rows


def _build_cache(survey, rho_fn, results: dict, args) -> dict:
    """Flatten everything the combined figure needs into plain arrays - the
    compute/plot decoupling point (see ``ert2d/viz/cache.py``)."""
    from ert2d.viz.sections import flatten_cell_polys

    x_lim = (float(survey.electrode_x.min()), float(survey.electrode_x.max()))
    z_lim = float(survey.z_max)
    xg = np.linspace(*x_lim, 300)
    zg = np.linspace(-z_lim, 0.0, 150)
    Xg, Zg = np.meshgrid(xg, zg)
    true_rho = rho_fn(Xg, Zg)

    arrays: dict = {
        "kinds": np.array(list(results.keys())),
        "electrode_x": np.asarray(survey.electrode_x, float),
        "z_max": z_lim,
        "true_x": xg,
        "true_z": zg,
        "true_rho": true_rho,
    }
    for kind, r in results.items():
        pm, res = r["pm"], r["res"]
        poly_verts, cell_idx = flatten_cell_polys(pm.cell_polys)
        arrays[f"{kind}__rho_cell"] = np.asarray(res.rho_cell, float)
        arrays[f"{kind}__poly_verts"] = poly_verts
        arrays[f"{kind}__poly_cell_idx"] = cell_idx
        arrays[f"{kind}__rhoa_obs"] = np.asarray(res.rhoa_obs, float)
        arrays[f"{kind}__rhoa_calc"] = np.asarray(res.rhoa_calc, float)
        arrays[f"{kind}__n_param"] = int(pm.n_param)
        arrays[f"{kind}__n_core_param"] = int(r["n_core_param"])
        arrays[f"{kind}__core_mask"] = np.asarray(r["core_mask"], bool)
        arrays[f"{kind}__misfit"] = float(res.misfit)
        arrays[f"{kind}__iters"] = int(len(res.history))
    return arrays


def _results_from_cache(arrays: dict):
    class _SurveyLike:
        pass

    survey = _SurveyLike()
    survey.electrode_x = np.asarray(arrays["electrode_x"], float)
    survey.z_max = float(np.asarray(arrays["z_max"]).item())

    true_model = dict(x=np.asarray(arrays["true_x"], float),
                      z=np.asarray(arrays["true_z"], float),
                      rho=np.asarray(arrays["true_rho"], float))

    results = {}
    for kind in [str(k) for k in arrays["kinds"]]:
        results[kind] = dict(
            kind=kind,
            rho_cell=np.asarray(arrays[f"{kind}__rho_cell"], float),
            poly_verts=[np.asarray(v, float) for v in arrays[f"{kind}__poly_verts"]],
            poly_cell_idx=np.asarray(arrays[f"{kind}__poly_cell_idx"], int),
            rhoa_obs=np.asarray(arrays[f"{kind}__rhoa_obs"], float),
            rhoa_calc=np.asarray(arrays[f"{kind}__rhoa_calc"], float),
            n_param=int(np.asarray(arrays[f"{kind}__n_param"]).item()),
            n_core_param=int(np.asarray(arrays[f"{kind}__n_core_param"]).item()),
            core_mask=np.asarray(arrays[f"{kind}__core_mask"], bool),
            misfit=float(np.asarray(arrays[f"{kind}__misfit"]).item()),
            iters=int(np.asarray(arrays[f"{kind}__iters"]).item()),
        )
    return survey, true_model, results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dat", type=Path, nargs="?", default=DEFAULT_GEOMETRY,
                    help="template .dat providing electrode/array geometry")
    ap.add_argument("--kinds", nargs="+", choices=KINDS, default=list(KINDS),
                    help="model discretizations to invert, all from the SAME "
                         "shared synthetic dataset (default: all three)")
    ap.add_argument("--cell-x", type=float, default=6.0, help="checkerboard tile width (m)")
    ap.add_argument("--cell-z", type=float, default=3.0, help="checkerboard tile height (m)")
    ap.add_argument("--contrast", type=float, default=2.0, help="rho = bg * contrast^{+-1}")
    ap.add_argument("--bg", type=float, default=100.0)
    ap.add_argument("--noise", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-iter", type=int, default=10)
    ap.add_argument("--surface-div", type=int, default=2)
    ap.add_argument("--results-dir", type=Path, default=None,
                    help="directory to write the .png/.npz/.json cache into "
                         "(default: package root, same as before)")
    ap.add_argument("--depth-exaggeration", type=float, default=DEPTH_EXAGGERATION)
    ap.add_argument("--replot-from", type=Path, default=None,
                    help="skip mesh/inversion entirely and re-plot from a "
                         "previously written checkerboard_<stem>.npz cache")
    args = ap.parse_args()

    out_dir = args.results_dir or Path(__file__).resolve().parents[1]

    if args.replot_from is not None:
        from ert2d.viz.cache import load_cache
        arrays, meta = load_cache(args.replot_from)
        stem = meta.get("stem", args.replot_from.stem.removeprefix("checkerboard_"))
        print(f"replotting from cache: {args.replot_from}  (stem={stem})")
        survey, true_model, results = _results_from_cache(arrays)
        _plot_core(survey, true_model, results, meta, stem, out_dir,
                  args.depth_exaggeration)
        return

    geometry = read_dat(args.dat)
    rho_fn = checkerboard_rho(args.cell_x, args.cell_z, bg=args.bg, contrast=args.contrast)

    # ---- ONE shared checkerboard dataset, forward-modeled once ------- #
    # Same pattern as synthetic_recovery.py's Issue-5 guarantee: synthesize()
    # is called exactly ONCE here, producing ONE Survey (one rhoa array, one
    # noise draw). That identical `survey` object - not a re-generated one
    # per --kind - is passed unchanged into build_param_mesh/invert for every
    # kind below, so all three discretizations are compared on IDENTICAL data.
    survey, _, _ = synthesize(geometry, rho_fn, noise=args.noise, seed=args.seed)
    survey_id = id(survey)
    print(f"{args.dat.name}: {survey.n_data} data, {survey.n_electrodes} electrodes  "
          f"checkerboard cell {args.cell_x}x{args.cell_z} m, contrast x{args.contrast}, "
          f"noise={args.noise}, seed={args.seed}")
    print(f"shared synthetic dataset: id(survey)={survey_id}  -> the identical "
          f"`survey` object is passed unchanged to build_param_mesh/invert for "
          f"ALL kinds below ({', '.join(args.kinds)}); nothing regenerates or "
          f"re-noises the data per kind.\n")

    results = {}
    for kind in args.kinds:
        pm = build_param_mesh(survey, kind=kind, surface_div=args.surface_div)
        res = invert(survey, pm, max_iter=args.max_iter, tol=float(os.environ.get('ERT_TOL', 0.03)))
        assert id(survey) == survey_id            # re-assert no per-kind data drift

        # "core" = electrode-span x [0, z_max] only, excluding the wing/
        # depth_factor padding that build_param_mesh intentionally still
        # parameterizes (reporting-only; see core_region_mask docstring).
        core_mask = core_region_mask(pm, survey)
        n_core_param = int(core_mask.sum())
        print(f"kind={kind:9} {pm.n_param:5d} params ({n_core_param} core)  "
              f"final RMS {res.misfit:.2f}%  "
              f"iters {len(res.history)}  (survey id {id(survey)})")

        rows = recovery_by_depth(pm, res.rho_cell, rho_fn, args.bg)
        print(f"  {'depth(m)':>10}{'n_cells':>9}{'amp_ratio':>11}{'corr':>8}")
        for depth, n, amp, corr in rows:
            print(f"  {depth:10.2f}{n:9d}{amp:11.3f}{corr:8.3f}"
                 if np.isfinite(amp) else f"  {depth:10.2f}{n:9d}{'--':>11}{'--':>8}")

        results[kind] = dict(kind=kind, pm=pm, res=res,
                             core_mask=core_mask, n_core_param=n_core_param)

    stem = args.dat.stem
    from ert2d.viz.cache import save_cache
    cache_arrays = _build_cache(survey, rho_fn, results, args)
    meta = dict(stem=stem, dat=str(args.dat), kinds=args.kinds,
               cell_x=args.cell_x, cell_z=args.cell_z, contrast=args.contrast,
               bg=args.bg, noise=args.noise, seed=args.seed)
    cache_path = save_cache(out_dir / f"checkerboard_{stem}.npz", cache_arrays, meta=meta)
    print(f"\nwrote cache {cache_path}  (reload with --replot-from to re-plot "
          f"without recomputation)")

    survey_like, true_model, plain_results = _results_from_cache(cache_arrays)
    _plot_core(survey_like, true_model, plain_results, meta, stem, out_dir,
              args.depth_exaggeration)


def _plot_core(survey, true_model, results: dict, meta: dict, stem, out_dir,
              depth_exaggeration=DEPTH_EXAGGERATION):
    """Draw the single combined figure: row 1 = true checkerboard model
    (+ a caption cell in place of a crossplot, since there's no inversion to
    compare data against), rows 2-4 = rect / triangle / voronoi recovered
    model sections, each paired with its measured-vs-calculated crossplot.
    Works identically whether ``results`` was just computed or reloaded from
    a ``.npz`` cache via ``--replot-from``."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from ert2d.viz.sections import (crossplot, format_log_colorbar,
                                        panel_figsize, model_section_from_arrays)
    except ImportError:
        return

    x_lim = (float(survey.electrode_x.min()), float(survey.electrode_x.max()))
    z_lim = float(survey.z_max)
    bg = float(meta.get("bg", 100.0))
    contrast = float(meta.get("contrast", 2.0))
    lo, hi = bg / contrast ** 2, bg * contrast ** 2     # shared linear rho colour scale

    kinds_present = [k for k in ROW_ORDER if k in results]
    n_rows = 1 + len(kinds_present)

    col_w, row_h = panel_figsize(x_lim, (-z_lim, 0.0), depth_exaggeration,
                                 width=6.0, margin=1.5, min_height=3.0)
    xp_w = 4.3
    fig, axes = plt.subplots(
        n_rows, 2, figsize=(col_w + xp_w, n_rows * row_h), layout="constrained",
        gridspec_kw=dict(width_ratios=[col_w, xp_w]))
    if n_rows == 1:
        axes = axes[None, :]

    # ---- row 1: true checkerboard model + caption ------------------- #
    ax_true, ax_cap = axes[0]
    im = ax_true.pcolormesh(true_model["x"], true_model["z"], np.log10(true_model["rho"]),
                            cmap="turbo", vmin=np.log10(lo), vmax=np.log10(hi),
                            shading="auto")
    ax_true.plot(survey.electrode_x, np.zeros_like(survey.electrode_x), "v",
                color="0.1", ms=4, clip_on=False)
    ax_true.set_aspect(depth_exaggeration)
    ax_true.set_xlim(*x_lim); ax_true.set_ylim(-z_lim, 0.0)
    ax_true.set_xlabel("Distance (m)"); ax_true.set_ylabel("Depth (m)")
    ax_true.set_title("true checkerboard model")
    cb = fig.colorbar(im, ax=ax_true, fraction=0.046, pad=0.02)
    format_log_colorbar(cb); cb.set_label(r"$\rho$  ($\Omega\!\cdot$m)")

    ax_cap.axis("off")
    ax_cap.text(
        0.02, 0.98,
        "Checkerboard test setup\n"
        f"tile size: {meta.get('cell_x', '?')} m (x) × {meta.get('cell_z', '?')} m (z)\n"
        f"contrast: background × {contrast:g}$^{{\\pm1}}$  "
        f"({bg / contrast:.0f}–{bg * contrast:.0f} Ω·m)\n"
        f"background: {bg:.0f} Ω·m\n"
        f"noise: {meta.get('noise', '?')} (log-normal std on ρₐ)\n"
        f"electrodes: {survey.electrode_x.size}\n"
        f"kinds compared: {', '.join(kinds_present)}\n\n"
        "(no crossplot here - this row is the known\n"
        "ground truth, not an inversion result)",
        transform=ax_cap.transAxes, fontsize=10, va="top", ha="left",
        bbox=dict(boxstyle="round", fc="0.97", ec="0.7"))

    # ---- rows 2-4: rect / triangle / voronoi ------------------------- #
    for row, kind in enumerate(kinds_present, start=1):
        r = results[kind]
        ax_m, ax_x = axes[row]
        model_section_from_arrays(
            r["poly_verts"], r["poly_cell_idx"], r["rho_cell"], ax=ax_m,
            electrodes=survey.electrode_x, depth_exaggeration=depth_exaggeration,
            x_lim=x_lim, z_lim=z_lim, clim=(lo, hi),
            title=f"recovered ({kind})  RMS {r['misfit']:.2f}%  "
                  f"({r['n_param']} params)")
        crossplot(r["rhoa_obs"], r["rhoa_calc"], ax=ax_x,
                 title=f"{kind}: measured vs calculated ρₐ")

    fig.suptitle(f"{stem}: checkerboard test - shared dataset, "
                f"{n_rows - 1} discretization(s)  (depth exaggeration "
                f"{depth_exaggeration:.0f}×)", fontsize=13)
    out = Path(out_dir) / f"checkerboard_{stem}.png"
    fig.savefig(out, dpi=120)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
