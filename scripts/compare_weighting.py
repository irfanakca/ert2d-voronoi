"""Median data weights against no data weights: the same inversions of paper_tables.py from two result folders.

    python scripts/compare_weighting.py WEIGHTED_DIR UNWEIGHTED_DIR        -> UNWEIGHTED_DIR/comparison.md

Only inversions finished in both folders are used.  The RMS without weights of the weighted runs is recomputed from the
stored responses and the regenerated noisy data.
"""
from __future__ import annotations

import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_tables import CB, CB_NOISE, SUITE, TITLE            # noqa: E402
from synthetic_truth import add_noise                          # noqa: E402

NAMES = {"v": "Voronoi", "t": "Triangular (natural)", "t_eq": "Triangular (equal)", "r1": "Rect. 1/spacing (natural)", "r1_eq": "Rect. 1/spacing (equal)",
         "r2": "Rect. 2/spacing (natural)", "r2_eq": "Rect. 2/spacing (equal)", "v_free": "Voronoi (free)", "t_free": "Triangular (free)",
         "r1_free": "Rect. 1/spacing (free)", "c_v": "Voronoi (coarse)", "c_t": "Triangular (coarse)", "c_r": "Rect. (coarse)",
         "f_v": "Voronoi (fine)", "f_t": "Triangular (fine)", "f_r": "Rect. (fine)"}


def load(folder):
    clean = {f.stem: pickle.load(open(f, "rb"))["rhoa"] for f in (folder / "prep").glob("*.pkl")}
    out = {}
    for f in (folder / "jobs").glob("*.pkl"):
        rec = pickle.load(open(f, "rb"))
        r = rec["row"]
        noise = CB_NOISE if r["model"] in CB else 0.03
        d = add_noise(clean[r["model"]], noise, np.random.default_rng(r["seed"]))
        r["rms0"] = float(100 * np.sqrt(np.mean(np.log(d / rec["rhoa_calc"]) ** 2)))
        r["target"] = 100 * noise
        out[(r["model"], r["mesh"], r["variant"], r["weights"], r["seed"])] = r
    return out


def main():
    a, b = load(Path(sys.argv[1])), load(Path(sys.argv[2]))
    both = sorted(set(a) & set(b))
    groups = defaultdict(list)
    for k in both:
        groups[k[:4]].append(k)
    L = [f"{len(both)} inversions in both folders ({len(a)} weighted, {len(b)} unweighted).", ""]

    def table(title, head, body):
        L.extend([f"### {title}", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)])
        L.extend("| " + " | ".join(str(c) for c in r) + " |" for r in body)
        L.append("")

    m = lambda src, ks, key: float(np.mean([src[k][key] for k in ks]))                      # noqa: E731
    body = []
    for mod in list(SUITE) + list(CB):
        ks = [k for k in both if k[0] == mod and k[2] == "base" and k[3] == "geo"]
        if ks:
            body.append([TITLE.get(mod, mod), len(ks), f"{m(a, ks, 'err'):.3f} → {m(b, ks, 'err'):.3f}", f"{100 * (m(b, ks, 'err') / m(a, ks, 'err') - 1):+.1f}",
                         f"{sum(b[k]['err'] < a[k]['err'] for k in ks)}/{len(ks)}", f"{m(a, ks, 'rms0'):.2f} → {m(b, ks, 'rms0'):.2f}", f"{m(a, ks, 'iters'):.1f} → {m(b, ks, 'iters'):.1f}",
                         f"{m(a, ks, 't'):.0f} → {m(b, ks, 't'):.0f}", f"{sum(a[k]['rms'] > a[k]['target'] for k in ks)} → {sum(b[k]['rms'] > b[k]['target'] for k in ks)}"])
    table("By model, no prior, geometric smoothing weights (weighted → unweighted)",
          ["model", "inversions", "error", "change %", "lower error", "RMS without weights %", "iterations", "time s", "target not reached"], body)

    body = []
    for g, ks in sorted(groups.items(), key=lambda q: (q[0][2] != "base", (list(SUITE) + list(CB)).index(q[0][0]), q[0][3], q[0][1])):
        x, y = m(a, ks, "err"), m(b, ks, "err")
        body.append([g[0], NAMES[g[1]], g[2], g[3], len(ks), f"{x:.3f}", f"{y:.3f}", f"{100 * (y / x - 1):+.1f}",
                     f"{m(a, ks, 'err_layer'):.3f} → {m(b, ks, 'err_layer'):.3f}" if g[0] == "emb" else "–", f"{m(a, ks, 'rms0'):.2f}", f"{m(b, ks, 'rms0'):.2f}",
                     f"{m(b, ks, 'iters'):.1f}", f"{m(a, ks, 'rho_min'):.3g}–{m(a, ks, 'rho_max'):.3g}", f"{m(b, ks, 'rho_min'):.3g}–{m(b, ks, 'rho_max'):.3g}"])
    table("By mesh", ["model", "scheme", "variant", "smoothing", "seeds", "error, weighted", "error, unweighted", "change %", "layer error", "RMS0 weighted", "RMS0 unweighted",
                      "iterations unw.", "rho range weighted", "rho range unw."], body)

    body = []
    for mod in SUITE:
        for label, meshes in (("equal", ("v", "t_eq", "r1_eq", "r2_eq")), ("natural", ("v", "t", "r1", "r2"))):
            row = [mod, label]
            for src in (a, b):
                e = {x: m(src, groups[(mod, x, "base", "geo")], "err") for x in meshes if groups.get((mod, x, "base", "geo"))}
                row.append(", ".join(f"{x.split('_')[0]} {v:.3f}" for x, v in sorted(e.items(), key=lambda q: q[1])))
            body.append(row)
    table("Order of the schemes (lowest error first)", ["model", "comparison", "weighted", "unweighted"], body)
    Path(sys.argv[2], "comparison.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
