"""Stand-alone inversion times of the long profile (one inversion at a time, two threads)."""
import os
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "2"
import json, pickle, sys, time, warnings
from pathlib import Path
import numpy as np

warnings.simplefilter("ignore")
P = Path(__file__).resolve().parents[1]; BASE = Path(sys.argv[1])
sys.path[:0] = [str(P), str(P / "scripts")]
import paper_field as pf
from ert2d.inversion import invert
from ert2d.inversion.regularization import fv_energy_laplacian

f = BASE / "tables/times_alone.json"
out = json.load(open(f))
M = pickle.load(open(BASE / "field/mesh/long_profile.pkl", "rb"))["pms"]
sv = pf.survey("long_profile", 1)
for k, pm in M.items():
    C = fv_energy_laplacian(pm.cell_polys, pm.seeds if pm.kind == "voronoi" else None)
    t = time.perf_counter()
    r = invert(sv, pm, C=C, roughness_form="C", max_iter=pf.PROFILE["iters"], tol=0.0, lambda_mode="cool", lam0=pf.PROFILE["lam0"], cool=pf.PROFILE["cool"], rho_bound_factor=np.inf)
    out["long_profile " + k] = (round(time.perf_counter() - t, 2), len(r.history), round(float(r.misfit), 2))
    print(k, out["long_profile " + k], flush=True)
json.dump(out, open(f, "w"), indent=1)
