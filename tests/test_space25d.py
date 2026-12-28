"""Forward solver against analytic solutions, for all three parameterizations."""

from __future__ import annotations

import pickle
from types import SimpleNamespace

import numpy as np
import pytest

from ert2d.fem import forward_mesh
from ert2d.fem.space25d import build_mesh25d, extend_mesh, grade_mesh
from ert2d.fem.shape import tri_geom
from ert2d.mesh.parameterize import _grid_mesh, build_param_mesh

XE = np.arange(21.0)


def _quads():
    q = [(i, i + 3 * a, i + a, i + 2 * a) for a in range(1, 6) for i in range(21 - 3 * a)]
    q += [(i + 1, i, i + 1 + n, i + 2 + n) for n in range(1, 7) for i in range(19 - n)]
    return np.array(q)


QUAD = _quads()


def _analytic(pot):
    c1, c2, p1, p2 = QUAD.T
    d = lambda f: (f(XE[c1], XE[p1]) - f(XE[c1], XE[p2]) - f(XE[c2], XE[p1]) + f(XE[c2], XE[p2]))   # noqa: E731
    return d(pot) / d(lambda a, b: 1.0 / np.abs(a - b))


def layered(h, r1, r2):
    k, m = (r2 - r1) / (r2 + r1), np.arange(1, 2001)

    def pot(a, b):
        r = np.abs(a - b)
        return r1 * (1 / r + 2 * (k ** m / np.sqrt(r[:, None] ** 2 + (2 * m * h) ** 2)).sum(1))
    return _analytic(pot)


def contact(xc, rl, rr):
    def pot(s, r):
        a, b = np.where(s < xc, rl, rr), np.where(s < xc, rr, rl)
        k, d = (b - a) / (b + a), np.abs(r - s)
        with np.errstate(divide="ignore"):
            return np.where((r < xc) == (s < xc), a * (1 / d + k / np.abs(2 * xc - s - r)), a * (1 + k) / d)
    return _analytic(pot)


@pytest.fixture(scope="module")
def grid():
    """Coarse structured mesh with nodes on x = 10.5 and z = -2."""
    P, T, _ = _grid_mesh(np.arange(-3, 23.01, 0.5), -np.array([0, 0.5, 1, 1.5, 2, 3, 4.5, 7, 10.0]))
    en = np.array([np.argmin(np.hypot(P[0] - x, P[1])) for x in XE])
    return P, T, en


@pytest.mark.parametrize("r2", [10.0, 1000.0])
@pytest.mark.parametrize("case", ["contact", "layer"])
def test_analytic(grid, case, r2):
    P, T, en = grid
    c = P[:, T].mean(axis=1)
    rho = np.where((c[0] > 10.5) if case == "contact" else (c[1] < -2.0), r2, 100.0)
    ref = contact(10.5, 100.0, r2) if case == "contact" else layered(2.0, 100.0, r2)
    space, src = build_mesh25d(P, T, en)
    err = space.forward(1.0 / rho[src], QUAD).rhoa / ref - 1.0
    assert np.sqrt(np.mean(err ** 2)) < 0.006
    assert np.abs(err).max() < 0.02


def test_mesh_operations_keep_area_and_conformity(grid):
    P, T, en = grid
    P1, T1, parent = grade_mesh(P, T, P[:, en].T, 0.25)
    a0, a1 = tri_geom(P, T).area, tri_geom(P1, T1).area
    np.testing.assert_allclose(np.bincount(parent, a1, minlength=T.shape[1]), a0)       # children tile the parent
    P2, T2, src = extend_mesh(P1, T1, 50.0, h0=1.0)
    np.testing.assert_allclose(tri_geom(P2, T2).area.sum(), (26 + 100) * (10 + 50))     # no gap, no overlap
    e = np.sort(np.hstack([T2[[0, 1]], T2[[1, 2]], T2[[2, 0]]]), axis=0)
    _, n = np.unique(e, axis=1, return_counts=True)
    assert n.max() == 2
    assert np.array_equal(src[:T1.shape[1]], np.arange(T1.shape[1]))


@pytest.mark.parametrize("kind", ["voronoi", "triangle", "rect"])
def test_parameter_meshes(kind):
    survey = SimpleNamespace(electrode_x=XE, electrode_z=np.zeros(21), spacing=1.0, z_max=3.0, dz1=0.5)
    pm = build_param_mesh(survey, kind=kind, padding="prolong")
    fm = forward_mesh(pm)
    assert fm.owner.min() >= 0
    rho = 100.0 * np.exp(np.random.default_rng(0).normal(0.0, 0.4, pm.n_param))
    ra, J = fm.space.jacobian(fm.sigma(rho, 0.01), QUAD, rho, fm.cell_elements)
    np.testing.assert_allclose(ra, fm.space.forward(fm.sigma(rho, 0.01), QUAD).rhoa, rtol=1e-10)
    np.testing.assert_allclose(J.sum(1), -1.0, atol=1e-8)                 # rho_a scales with rho
    c, h = pm.n_param // 3, 1e-3
    up, dn = rho.copy(), rho.copy()
    up[c] *= np.exp(-h)
    dn[c] *= np.exp(h)
    fd = (np.log(fm.space.forward(fm.sigma(up, 0.01), QUAD).rhoa) - np.log(fm.space.forward(fm.sigma(dn, 0.01), QUAD).rhoa)) / (2 * h)
    assert np.abs(fd - J[:, c]).max() < 1e-6
    # same accuracy for every parameterization: against a much finer forward mesh
    fine = forward_mesh(pm, h0=0.125, slope=0.25)
    err = ra / fine.space.forward(fine.sigma(rho, 0.01), QUAD).rhoa - 1.0
    assert np.sqrt(np.mean(err ** 2)) < 0.006


def test_pickle_keeps_mesh_only(grid):
    space, src = build_mesh25d(*grid)
    blob = pickle.dumps(space)
    assert len(blob) < 1.5 * (space.points.nbytes + space.tris.nbytes) + 2000
    s2 = pickle.loads(blob)
    sig = np.where(src % 3 == 0, 0.02, 0.01)
    np.testing.assert_allclose(s2.forward(sig, QUAD).rhoa, space.forward(sig, QUAD).rhoa)
