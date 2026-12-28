"""2.5-D DC forward operator with a proper inverse Fourier transform.

:class:`ert2d.fem.forward.FemSpace` reproduces the MATLAB code, which uses one
wavenumber and Neumann boundaries on a narrow domain (3-10 % error against
analytic solutions).  :class:`Space25D` replaces it:

* 9 wavenumbers, Gauss-Legendre + Gauss-Laguerre quadrature of the inverse
  cosine transform (LaBrecque et al. 1996; Kemna 2000);
* mixed boundary condition on the sides and the bottom (Dey & Morrison 1979);
* a graded outer ring (:func:`extend_mesh`) that moves these boundaries far away;
* refinement around the electrodes with one size rule for all parameterizations
  (:func:`grade_mesh`); triangles are only split, so the parameter-cell
  boundaries stay element edges.

The apparent resistivity is the ratio to the homogeneous response on the same
mesh.  The sparse systems are factorized directly (SuperLU), one factorization
per wavenumber for all electrodes; the Jacobian needs no further solves.
"""

from __future__ import annotations

from dataclasses import dataclass

import os

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.spatial import cKDTree
from scipy.special import k0e, k1e, roots_laguerre, roots_legendre

from ert2d.fem.assembly import _CI, _RI, element_entries
from ert2d.fem.forward import ForwardResult
from ert2d.fem.go2d import voltage_diff
from ert2d.fem.shape import tri_geom


def wavenumbers(rmin: float, n_leg: int = 5, n_lag: int = 4):
    """Abscissae and weights: ``phi(r) = sum_i w_i phi~(r, k_i)``.

    ``[0, k0]``, ``k0 = 1/(2 rmin)``: Gauss-Legendre in ``t``, ``k = k0 t^2``;
    ``[k0, inf)``: Gauss-Laguerre.  ``rmin`` is the smallest electrode distance.
    """
    kc = 1.0 / (2.0 * rmin)
    t, wt = roots_legendre(n_leg)
    t, wt = 0.5 * (t + 1.0), 0.5 * wt
    u, wu = roots_laguerre(n_lag)
    k = np.concatenate([kc * t ** 2, kc * (1.0 + u)])
    w = np.concatenate([wt * 2.0 * kc * t, wu * np.exp(u) * kc])
    return k, w * 2.0 / np.pi


# --------------------------------------------------------------------------- #
# mesh operations
# --------------------------------------------------------------------------- #
def refine_mesh(points, tris, times: int = 1):
    """Split every triangle into four, ``times`` times.  Returns
    ``(points, tris, parent)``; the old nodes keep their indices."""
    P, T = np.asarray(points, float), np.asarray(tris, int)
    parent = np.arange(T.shape[1])
    for _ in range(int(times)):
        n, m = P.shape[1], T.shape[1]
        e = np.sort(np.hstack([T[[0, 1]], T[[1, 2]], T[[2, 0]]]), axis=0)
        ue, inv = np.unique(e, axis=1, return_inverse=True)
        a, b, c = (n + np.ravel(inv)).reshape(3, m)          # midpoints of 01, 12, 20
        P = np.hstack([P, 0.5 * (P[:, ue[0]] + P[:, ue[1]])])
        T = np.hstack([[T[0], a, c], [a, T[1], b], [c, b, T[2]], [a, b, c]])
        parent = np.tile(parent, 4)
    return P, T, parent


def grade_mesh(points, tris, sources, h0: float, slope: float = 0.35, max_pass: int = 12):
    """Local refinement around the electrodes, the same rule for every mesh: a
    triangle is split while its longest edge exceeds ``max(h0, slope * r)``, ``r``
    the distance to the nearest electrode.  Red-green splitting: marked triangles
    into four, neighbours with one split edge into two, so the mesh stays
    conforming and the edges of the input mesh are kept.
    Returns ``(points, tris, parent)``."""
    P, T = np.asarray(points, float), np.asarray(tris, int)
    parent = np.arange(T.shape[1])
    tree = cKDTree(np.asarray(sources, float))
    for _ in range(max_pass):
        n, m = P.shape[1], T.shape[1]
        e = np.sort(np.hstack([T[[0, 1]], T[[1, 2]], T[[2, 0]]]), axis=0)
        ue, inv = np.unique(e, axis=1, return_inverse=True)
        inv = np.ravel(inv).reshape(3, m)
        length = np.hypot(*(P[:, ue[0]] - P[:, ue[1]]))
        r = np.min([tree.query(P[:, T[i]].T)[0] for i in range(3)]
                   + [tree.query(P[:, T].mean(axis=1).T)[0]], axis=0)
        red = length[inv].max(0) > np.maximum(h0, slope * r) * (1 + 1e-9)
        if not red.any():
            break
        while True:                                     # two or more split edges -> split into four
            cut = np.zeros(ue.shape[1], bool)
            cut[inv[:, red].ravel()] = True
            grown = red | (cut[inv].sum(0) >= 2)
            if np.array_equal(grown, red):
                break
            red = grown
        num = np.full(ue.shape[1], -1)
        num[cut] = n + np.arange(cut.sum())
        P = np.hstack([P, 0.5 * (P[:, ue[0, cut]] + P[:, ue[1, cut]])])
        mid = num[inv]
        a, b, c = mid[:, red]
        t0, t1, t2 = T[:, red]
        parts = [np.array([t0, a, c]), np.array([a, t1, b]), np.array([c, b, t2]), np.array([a, b, c])]
        pars = [parent[red]] * 4
        keep = cut[inv].sum(0) == 0
        parts.append(T[:, keep])
        pars.append(parent[keep])
        for i in range(3):                              # one split edge (i, i+1)
            g = ~red & (mid[i] >= 0)
            u, v, o, q = T[i, g], T[(i + 1) % 3, g], T[(i + 2) % 3, g], mid[i, g]
            parts += [np.array([u, q, o]), np.array([q, v, o])]
            pars += [parent[g]] * 2
        T, parent = np.hstack(parts), np.concatenate(pars)
    return P, T, parent


def _boundary_edges(tris):
    """Edges that belong to one triangle: ``(edges (2, E), triangle, local a, local b)``."""
    m = tris.shape[1]
    la = np.repeat([0, 1, 2], m)
    lb = np.repeat([1, 2, 0], m)
    t = np.tile(np.arange(m), 3)
    e = np.vstack([tris[la, t], tris[lb, t]])
    _, idx, cnt = np.unique(np.sort(e, axis=0), axis=1, return_index=True, return_counts=True)
    i = idx[cnt == 1]
    return e[:, i], t[i], la[i], lb[i]


def _graded(length: float, h0: float, growth: float) -> np.ndarray:
    """Distances from 0 (excluded) to ``length`` (included) with growing steps."""
    d, h = [], h0
    while (d[-1] if d else 0.0) + 1.5 * h < length:
        h *= growth
        d.append((d[-1] if d else 0.0) + h)
    return np.array(d + [length])


def extend_mesh(points, tris, reach: float, *, growth: float = 1.5, h0: float | None = None):
    """Add a ring of width ``reach`` (left, right, below) around a mesh whose
    sides are vertical and whose bottom is horizontal.  The side nodes are
    extruded horizontally and the bottom nodes vertically with growing steps
    (first step ``h0``), so every strip of the ring continues exactly one
    boundary element and layers of the model stay layers.

    Returns ``(points, tris, source)``: old nodes and triangles come first,
    ``source[e]`` is the input triangle that ring element ``e`` prolongs."""
    P, T = np.asarray(points, float), np.asarray(tris, int)
    x, z = P
    x0, x1, zb = x.min(), x.max(), z.min()
    tol = 1e-6 * (x1 - x0)
    e, et, _, _ = _boundary_edges(T)
    bn = np.unique(e)
    left = bn[np.abs(x[bn] - x0) < tol]
    right = bn[np.abs(x[bn] - x1) < tol]
    bot = bn[np.abs(z[bn] - zb) < tol]
    left, right = left[np.argsort(z[left])], right[np.argsort(z[right])]       # bottom -> top
    bot = bot[np.argsort(x[bot])]                                              # left -> right
    edge_tri = {(min(i, j), max(i, j)): k for (i, j), k in zip(e.T.tolist(), et.tolist())}
    d = np.concatenate([[0.0], _graded(reach, (h0 or 0.02 * (x1 - x0)) / growth, growth)])
    nd = len(d)
    new_p, new_t, new_s, count = [], [], [], P.shape[1]

    def add(xy):
        nonlocal count
        new_p.append(xy)
        count += len(xy)
        return np.arange(count - len(xy), count)

    def strips(G, src):
        """Triangulate the node grid ``G[i, j]``; ``src[i]`` for the cells between rows i, i+1."""
        for i in range(G.shape[0] - 1):
            for j in range(G.shape[1] - 1):
                q = G[i, j], G[i + 1, j], G[i + 1, j + 1], G[i, j + 1]
                if (i + j) % 2:
                    q = q[1:] + q[:1]
                new_t.extend([(q[0], q[1], q[2]), (q[0], q[2], q[3])])
                new_s.extend([src[i]] * 2)

    def extrude(nodes, direction):
        G = np.empty((len(nodes), nd), int)
        G[:, 0] = nodes
        for j in range(1, nd):
            G[:, j] = add(P[:, nodes].T + d[j] * np.asarray(direction))
        return G

    def edge_sources(nodes):
        return [edge_tri[(min(i, j), max(i, j))] for i, j in zip(nodes[:-1].tolist(), nodes[1:].tolist())]

    GL, GR, GB = extrude(left, (-1.0, 0.0)), extrude(right, (1.0, 0.0)), extrude(bot, (0.0, -1.0))
    sl, sr = edge_sources(left), edge_sources(right)
    strips(GL, sl)
    strips(GR, sr)
    strips(GB, edge_sources(bot))
    for G, col, s in ((GL, 0, sl[0]), (GR, -1, sr[0])):                         # lower corners
        C = np.empty((nd, nd), int)
        C[0] = G[0]
        C[:, 0] = GB[col]
        sx = -1.0 if col == 0 else 1.0
        cx = x0 if col == 0 else x1
        for i in range(1, nd):
            C[i, 1:] = add(np.column_stack([cx + sx * d[1:], np.full(nd - 1, zb - d[i])]))
        strips(C, [s] * nd)
    P2 = np.hstack([P, np.vstack(new_p).T])
    T2 = np.hstack([T, np.array(new_t).T])
    return P2, T2, np.concatenate([np.arange(T.shape[1]), new_s]).astype(int)


# --------------------------------------------------------------------------- #
# operator
# --------------------------------------------------------------------------- #
class Space25D:
    """Forward operator and Jacobian on a fixed mesh (multi-wavenumber)."""

    def __init__(self, points, tris, elec_nodes, *, n_leg: int = 5, n_lag: int = 4, mixed_bc: bool = True):
        self.points = np.asarray(points, float)
        self.tris = np.asarray(tris, int)
        self.elec_nodes = np.asarray(elec_nodes, int)
        self._opts = (n_leg, n_lag, mixed_bc)
        self._setup()

    def __getstate__(self):                          # results are pickled: keep the mesh only
        return dict(points=self.points, tris=self.tris, elec_nodes=self.elec_nodes, _opts=self._opts)

    def _setup(self):
        n_leg, n_lag, mixed_bc = self._opts
        self.n = self.points.shape[1]
        self.geom = tri_geom(self.points, self.tris)
        pe = self.points[:, self.elec_nodes]
        d = np.hypot(pe[0][:, None] - pe[0], pe[1][:, None] - pe[1])
        self.k, self.w = wavenumbers(d[d > 0].min(), n_leg, n_lag)
        one = np.ones(self.tris.shape[1])
        self.entries = [element_entries(self.geom, one, k) for k in self.k]   # unit conductivity, (9, M)
        if mixed_bc:
            self._add_mixed_boundary(np.array([0.5 * (pe[0].min() + pe[0].max()), pe[1].mean()]))
        self._rows = np.concatenate([self.tris[i] for i in _RI])
        self._cols = np.concatenate([self.tris[j] for j in _CI])
        ne = len(self.elec_nodes)
        self._rhs = np.zeros((self.n, ne))
        self._rhs[self.elec_nodes, np.arange(ne)] = 0.5          # half-space symmetry, I = 1
        self._cells = None
        self.V_ref = self.potentials(one)

    def _add_mixed_boundary(self, src):
        """``sigma alpha phi`` on the side and bottom edges,
        ``alpha = k K1(kr)/K0(kr) cos(theta)``, r from the centre of the line."""
        e, t, la, lb = _boundary_edges(self.tris)
        x, z = self.points
        x0, x1, zb = x.min(), x.max(), z.min()
        tol = 1e-6 * (x1 - x0)
        on = lambda v, c: np.all(np.abs(v[e] - c) < tol, axis=0)                 # noqa: E731
        pos = {(i, j): q for q, (i, j) in enumerate(zip(_RI, _CI))}
        for mask, nrm in ((on(x, x0), (-1.0, 0.0)), (on(x, x1), (1.0, 0.0)), (on(z, zb), (0.0, -1.0))):
            a, b = self.points[:, e[0, mask]], self.points[:, e[1, mask]]
            L = np.hypot(*(b - a))
            dvec = 0.5 * (a + b) - src[:, None]
            r = np.hypot(*dvec)
            cos = (dvec[0] * nrm[0] + dvec[1] * nrm[1]) / r
            q = np.array([[pos[i, i], pos[j, j], pos[i, j], pos[j, i]]
                          for i, j in zip(la[mask], lb[mask])]).T.reshape(4, -1)
            for ent, k in zip(self.entries, self.k):
                v = k * k1e(k * r) / k0e(k * r) * np.clip(cos, 0.0, None) * L / 6.0
                for qi, f in zip(q, (2.0, 2.0, 1.0, 1.0)):
                    np.add.at(ent, (qi, t[mask]), f * v)

    def _solve(self, ik: int, sigma) -> np.ndarray:
        K = sp.csc_matrix(((self.entries[ik] * sigma).ravel(), (self._rows, self._cols)), shape=(self.n, self.n))
        # COLAMD: minimum-degree ordering degenerates on the structured (rectangular) meshes
        return spla.splu(K, permc_spec="COLAMD").solve(self._rhs)

    def potentials(self, sigma) -> np.ndarray:
        """(n_elec, n_elec) potentials at the electrodes for unit currents."""
        if not hasattr(self, "entries"):
            self._setup()                            # after unpickling
        sigma = np.broadcast_to(np.asarray(sigma, float), (self.tris.shape[1],))
        return sum(w * self._solve(i, sigma)[self.elec_nodes] for i, w in enumerate(self.w))

    def forward(self, sigma, quad) -> ForwardResult:
        V = self.potentials(sigma)                   # first: may rebuild V_ref
        return ForwardResult(rhoa=voltage_diff(V, quad) / voltage_diff(self.V_ref, quad), potentials=V)

    # ------------------------------------------------------------------ #
    def _setup_cells(self, cell_elements):
        """Per cell: its nodes and the unit stiffness rows restricted to its elements."""
        e2c = np.full(self.tris.shape[1], -1)
        for c, els in enumerate(cell_elements):
            e2c[els] = c
        own = np.nonzero(e2c >= 0)[0]
        key = e2c[own].astype(np.int64) * self.n + self.tris[:, own]        # (3, m)
        ukey, inv = np.unique(key.ravel(), return_inverse=True)
        inv = np.ravel(inv).reshape(3, -1)
        rows = np.concatenate([inv[i] for i in _RI])
        cols = np.concatenate([self.tris[j, own] for j in _CI])
        kb = [sp.csr_matrix((ent[:, own].ravel(), (rows, cols)), shape=(len(ukey), self.n)) for ent in self.entries]
        ptr = np.searchsorted(ukey // self.n, np.arange(len(cell_elements) + 1))
        self._cells = (cell_elements, ukey % self.n, ptr, kb)

    def jacobian(self, sigma, quad, prho, cell_elements):
        """``(rhoa, J)``, ``J = d ln(rhoa) / d ln(sigma_cell)``, by reciprocity."""
        sigma = np.asarray(sigma, float)
        if not hasattr(self, "entries"):
            self._setup()
        if self._cells is None or self._cells[0] is not cell_elements:
            self._setup_cells(cell_elements)
        _, node, ptr, kb = self._cells
        ne, nc = len(self.elec_nodes), len(cell_elements)
        S = np.zeros((nc, ne, ne))
        V = np.zeros((ne, ne))
        for i, w in enumerate(self.w):
            phi = self._solve(i, sigma)
            V += w * phi[self.elec_nodes]
            Q = kb[i] @ phi
            P = w * phi[node]
            for c in range(nc):
                s = slice(ptr[c], ptr[c + 1])
                S[c] += P[s].T @ Q[s]
        c1, c2, p1, p2 = np.asarray(quad).T
        dV = np.zeros((nc, len(c1)))
        for a, b, f in ((c1, p1, -2.0), (c1, p2, 2.0), (c2, p1, 2.0), (c2, p2, -2.0)):
            ok = (a >= 0) & (b >= 0)                              # rhs 0.5 -> factor 2
            dV[:, ok] += f * S[:, a[ok], b[ok]]
        dv = voltage_diff(V, quad)
        J = (dV / np.asarray(prho, float)[:, None] / dv).T
        return dv / voltage_diff(self.V_ref, quad), J


@dataclass
class ForwardMesh:
    """Forward mesh derived from a parameter mesh, and its cell ownership."""
    space: Space25D
    owner: np.ndarray             # element -> cell (-1: fixed background)
    cell_elements: list

    def sigma(self, prho, bg_sigma: float) -> np.ndarray:
        s = np.append(1.0 / np.asarray(prho, float), bg_sigma)
        return s[self.owner]


def build_mesh25d(points, tris, elec_nodes, *, h0: float | None = 0.25, slope: float = 0.35,
                  refine: int = 0, reach: float | None = None, growth: float = 1.5, **kw):
    """Refine + extend + build.  ``h0``: element size at the electrodes in units of the
    smallest electrode spacing (:func:`grade_mesh`; None = off); ``refine``: additional
    uniform refinements; ``reach``: ring width (default: five line lengths).
    Returns ``(space, source)`` with ``source[e]`` = the
    element of the input mesh whose conductivity element ``e`` takes; ring
    elements take that of the input element next to them (prolongation)."""
    P, T, parent = refine_mesh(points, tris, refine)
    pe = P[:, np.asarray(elec_nodes)].T
    xe = pe[:, 0]
    if h0 is not None:
        P, T, par2 = grade_mesh(P, T, pe, h0 * np.diff(np.sort(xe)).min(), slope)
        parent = parent[par2]
    reach = 5.0 * (xe.max() - xe.min()) if reach is None else reach
    src = parent
    if reach > 0:
        P, T, ring = extend_mesh(P, T, reach, growth=growth, h0=np.diff(np.sort(xe)).min())
        src = parent[ring]
    return Space25D(P, T, elec_nodes, **kw), src


def default_forward() -> str:
    """``"25d"`` (default) or ``"matlab"`` (one wavenumber), from ``$ERT_FORWARD``."""
    mode = os.environ.get("ERT_FORWARD", "25d")
    if mode not in ("25d", "matlab"):
        raise ValueError(f"ERT_FORWARD must be '25d' or 'matlab', got {mode!r}")
    return mode


def model_response(points, tris, elec_nodes, rho_elem, survey, *, h0: float = 0.125, slope: float = 0.35):
    """Apparent resistivities of a model given per element (synthetic data), on a
    forward mesh finer than the one of the inversions."""
    rho_elem = np.asarray(rho_elem, float)
    if default_forward() == "matlab":
        from ert2d.fem.forward import FemSpace
        return FemSpace.build(points, tris, elec_nodes, 1.0 / survey.z_max).forward(1.0 / rho_elem, survey.quad).rhoa
    space, src = build_mesh25d(points, tris, elec_nodes, h0=h0, slope=slope)
    return space.forward(1.0 / rho_elem[src], survey.quad).rhoa


def forward_mesh(pm, **kw) -> ForwardMesh:
    """Forward mesh of a :class:`~ert2d.mesh.voronoi_param.ParamMesh`."""
    space, src = build_mesh25d(pm.p2, pm.t2, pm.elec_nodes, **kw)
    owner = pm.element_to_param()[src]
    order = np.argsort(owner, kind="stable")
    cuts = np.searchsorted(owner[order], np.arange(pm.n_param + 1))
    return ForwardMesh(space, owner, [order[a:b] for a, b in zip(cuts[:-1], cuts[1:])])
