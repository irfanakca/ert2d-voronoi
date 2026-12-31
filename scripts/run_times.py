"""Inversion times measured one at a time with two threads (Figure 7, Tables 1 and 3).

    python scripts/run_times.py RESULTS_DIR      (RESULTS_DIR as written by paper_tables.py --out RESULTS_DIR/tables and paper_field.py)
"""
import sys,time,pickle,json,dataclasses,numpy as np,warnings
warnings.simplefilter('ignore')
from pathlib import Path
R=Path(__file__).resolve().parents[1]; sys.path[:0]=[str(R),str(R/'scripts')]; BASE=Path(sys.argv[1])
import paper_tables as pt, paper_field as pf, model_suite as ms
from synthetic_truth import add_noise
from ert2d.inversion import invert
from ert2d.inversion.regularization import fv_energy_laplacian
out={}
def go(tag,sv,pm,target):
    C=fv_energy_laplacian(pm.cell_polys,pm.seeds if pm.kind=='voronoi' else None)
    t=time.perf_counter(); r=invert(sv,pm,C=C,roughness_form='C',max_iter=40,tol=0.0,target_rms=target,rho_bound_factor=np.inf); t=time.perf_counter()-t
    out[tag]=(round(t,2),len(r.history),round(float(r.misfit),2)); print(tag,out[tag],flush=True); json.dump(out,open(BASE/'tables/times_alone.json','w'),indent=1)
M=pickle.load(open(BASE/'field/mesh/patara.pkl','rb'))['pms']
sv=pf.survey('patara',10)
for k,pm in M.items(): go('A6_10 '+k,sv,pm,2.0)
for mo,ml in (('emb',('v','t_eq','r1_eq','v_free','t_free','r1_free')),('step',('v','t_eq','r1_eq','r2_eq','t','r1','r2')),('blob',('v','t_eq','r1_eq','r2_eq','t','r1','r2'))):
    pr=pickle.load(open(BASE/f'tables/prep/{mo}.pkl','rb')); g=pt.geometry(mo); sp=ms.SPECS[mo]()
    sv=dataclasses.replace(g,rhoa=add_noise(pr['rhoa'],.03,np.random.default_rng(42))); sv.__post_init__()
    for m in ml: go(mo+' '+m,sv,pt.build(mo,m,'base',sv,pr['tune'],sp)[0],3.0)
