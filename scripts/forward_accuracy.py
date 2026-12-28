"""Forward accuracy against analytical solutions and a finer mesh, times and mesh quality (Table S5).

    python scripts/forward_accuracy.py RESULTS_DIR      (RESULTS_DIR as written by paper_tables.py --out RESULTS_DIR/tables)
"""
import sys,time,pickle,numpy as np,warnings
warnings.simplefilter('ignore')
from pathlib import Path
R=Path(__file__).resolve().parents[1]; sys.path[:0]=[str(R),str(R/'scripts'),str(R/'tests')]; BASE=Path(sys.argv[1])
import paper_tables as pt, model_suite as ms
from ert2d.fem import forward_mesh
from ert2d.fem.space25d import build_mesh25d
import test_space25d as ts
from ert2d.mesh.parameterize import _grid_mesh
P,T,_=_grid_mesh(np.arange(-3,23.01,.5),-np.array([0,.5,1,1.5,2,3,4.5,7,10.])); en=np.array([np.argmin(np.hypot(P[0]-x,P[1])) for x in ts.XE])
c=P[:,T].mean(1)
for r2 in (10.,1000.):
    for case in ('contact','layer'):
        rho=np.where((c[0]>10.5) if case=='contact' else (c[1]<-2),r2,100.); ref=ts.contact(10.5,100.,r2) if case=='contact' else ts.layered(2.,100.,r2)
        s,src=build_mesh25d(P,T,en); t=time.perf_counter(); e=100*(s.forward(1/rho[src],ts.QUAD).rhoa/ref-1); print(case,r2,'rms',round(np.sqrt(np.mean(e**2)),3),'max',round(abs(e).max(),3),'nodes',s.n,'t',round(time.perf_counter()-t,3),len(ref))
def q(P,T):
    a=[np.hypot(*(P[:,T[(i+1)%3]]-P[:,T[(i+2)%3]])) for i in range(3)]
    ang=[np.degrees(np.arccos(np.clip((a[(i+1)%3]**2+a[(i+2)%3]**2-a[i]**2)/(2*a[(i+1)%3]*a[(i+2)%3]),-1,1))) for i in range(3)]
    s=sum(a)/2; A=np.sqrt(np.maximum(s*(s-a[0])*(s-a[1])*(s-a[2]),1e-30)); return np.min(ang,0), np.max(a,0)*s/(2*np.sqrt(3)*A)
g=pt.geometry('step'); spec=ms.SPECS['step'](); tune=pickle.load(open(BASE/'tables/prep/step.pkl','rb'))['tune']
for mesh in ('v','t_eq','r1_eq','r2_eq','v_free','t_free','r1_free'):
    pm,_=pt.build('step',mesh,'base',g,tune,spec); fm=forward_mesh(pm); n=pm.n_param
    core=ms.core_n(pm,g)
    fine=forward_mesh(pm,h0=.125,slope=.2); er=[]
    for sd in range(3):
        rho=100*np.exp(np.random.default_rng(sd).normal(0,.4,n))
        er.append(100*(fm.space.forward(fm.sigma(rho,.01),g.quad).rhoa/fine.space.forward(fine.sigma(rho,.01),g.quad).rhoa-1))
    er=np.array(er); fm.space.jacobian(fm.sigma(rho,.01),g.quad,rho,fm.cell_elements)
    tf=[];tj=[]
    for _ in range(3):
        t=time.perf_counter(); fm.space.forward(fm.sigma(rho,.01),g.quad); tf.append(time.perf_counter()-t)
        t=time.perf_counter(); fm.space.jacobian(fm.sigma(rho,.01),g.quad,rho,fm.cell_elements); tj.append(time.perf_counter()-t)
    ang,asp=q(fm.space.points,fm.space.tris); nr=len(np.nonzero(np.abs(fm.space.points[:,fm.space.tris].mean(1)[0]-25)<28)[0])
    ins=(np.abs(fm.space.points[:,fm.space.tris].mean(1)[0]-25)<25)&(fm.space.points[:,fm.space.tris].mean(1)[1]>-g.z_max)
    print(mesh,'n',core,'nodes',fm.space.n,'fine',fine.space.n,'rms',round(np.sqrt(np.mean(er**2)),3),'max',round(abs(er).max(),2),'fwd',round(min(tf),2),'jac',round(min(tj),2),'angle min/5%/median in region',ang[ins].min().round(1),np.percentile(ang[ins],5).round(1),np.median(ang[ins]).round(1),'aspect med/95/max',np.median(asp[ins]).round(2),np.percentile(asp[ins],95).round(2),asp[ins].max().round(1),flush=True)
    nonconv=[p for p in pm.cell_polys if p.convex_hull.area>p.area*(1+1e-6)]; print('   nonconvex',len(nonconv),'of',len(pm.cell_polys))
