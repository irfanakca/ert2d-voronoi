"""Parameter meshes from scattered generators, as in the ELRIS2D web application.

The generators are a variable-radius Poisson-disk sample whose spacing grows linearly with depth, ``h(z) = h0 + g z``.  For the
Voronoi cells they are relaxed by Lloyd steps (generator -> centroid of its cell), for the triangles the interior nodes are smoothed.
Compared with the rows of generators in :mod:`ert2d.mesh.triangulate` the cells have no preferred alignment.
The cells are still the dual of the Delaunay triangulation of the generators, and the forward mesh is built from the cell boundaries.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import Delaunay, Voronoi, cKDTree

from ert2d.io.dat_reader import Survey
from ert2d.mesh.domain import build_domain
from ert2d.mesh.parameterize import prolong_padding, triangle_parameterization
from ert2d.mesh.triangulate import TriMesh
from ert2d.mesh.voronoi_param import ParamMesh, voronoi_parameterization

SEED = 20251


def poisson_disk(width, depth, size, margin=0.0, k=8, seed=SEED):
    """Points (x, depth) in ``[0, width] x [0, depth]`` at least 0.85 ``size(depth)`` apart."""
    rng = np.random.default_rng(seed)
    cand, z = [], 0.0
    while z < depth:
        dz = min(0.5 * float(size(z)), depth - z)
        n = int(np.ceil(k * width * dz / float(size(z + 0.5 * dz)) ** 2))
        cand.append(np.column_stack([width * rng.random(n), z + dz * rng.random(n)]))
        z += dz
    C = np.vstack(cand)
    if margin > 0:
        h = size(C[:, 1])
        C = C[(C[:, 0] > margin * h) & (width - C[:, 0] > margin * h) & (C[:, 1] > margin * size(0.0)) & (depth - C[:, 1] > margin * h)]
    C = C[rng.permutation(len(C))]
    near = cKDTree(C).query_ball_point(C, 0.85 * size(C[:, 1]))
    alive, keep = np.ones(len(C), bool), []
    for i in range(len(C)):
        if alive[i]:
            keep.append(i)
            alive[near[i]] = False
    return C[keep]


def _mirror(S, width, depth):
    """Generators and their images at the four sides: the sides become cell boundaries."""
    x, z = S.T
    return np.vstack([S, np.column_stack([-x, z]), np.column_stack([2 * width - x, z]), np.column_stack([x, -z]), np.column_stack([x, 2 * depth - z])])


def _centroids(S, width, depth):
    v = Voronoi(_mirror(S, width, depth))
    out = np.empty_like(S)
    for i in range(len(S)):
        P = v.vertices[v.regions[v.point_region[i]]]
        c = P.mean(axis=0)
        P = P[np.argsort(np.arctan2(P[:, 1] - c[1], P[:, 0] - c[0]))]
        x, y, x2, y2 = *P.T, *np.roll(P, -1, axis=0).T
        w = x * y2 - x2 * y
        out[i] = np.array([((x + x2) * w).sum(), ((y + y2) * w).sum()]) / (3 * w.sum())
    return out


def _size(h0, g, scale):
    return lambda z: scale * (h0 + g * np.asarray(z))


def scattered_voronoi(survey: Survey, *, h0: float, g: float = 0.1, scale: float = 1.0, lloyd: int = 5, wing: float = 3.0, seed: int = SEED) -> ParamMesh:
    """Voronoi cells of relaxed random generators; the padding takes the values of the nearest cells."""
    xe = np.asarray(survey.electrode_x, float)
    x0, width, depth = xe.min(), np.ptp(xe), float(survey.z_max)
    S = poisson_disk(width, depth, _size(h0, g, scale), seed=seed)
    for _ in range(lloyd):
        S = _centroids(S, width, depth)
    dom = build_domain(survey, wing=wing, depth_factor=1.5)
    M = _mirror(S, width, depth)
    M = np.column_stack([M[:, 0] + x0, -M[:, 1]])
    a, b = dom.x_bounds
    M = M[(M[:, 1] < 0) & (M[:, 0] > a) & (M[:, 0] < b) & (M[:, 1] > dom.z_bounds[0])]
    return prolong_padding(voronoi_parameterization(TriMesh(M.T, np.empty((3, 0), int)), dom), survey)


def scattered_triangles(survey: Survey, *, h0: float, g: float = 0.1, scale: float = 1.0, smooth: int = 4, wing: float = 3.0, seed: int = SEED) -> ParamMesh:
    """Triangles between scattered nodes; the electrodes are nodes, the sides of the model region are element edges."""
    import triangle as _tri
    xe = np.sort(np.asarray(survey.electrode_x, float))
    x0, width, depth = xe[0], np.ptp(xe), float(survey.z_max)
    size = _size(h0, g, scale)

    def nodes(length, h):
        t = [0.0]
        while t[-1] < length:
            t.append(t[-1] + float(h(t[-1])))
        return np.array(t) * length / t[-1]

    m = max(1, int(round(np.diff(xe).min() / float(size(0.0)))))
    top = np.unique(np.concatenate([a + (b - a) * np.arange(m + 1) / m for a, b in zip(xe[:-1], xe[1:])])) - x0
    bot, side = nodes(width, lambda t: size(depth)), nodes(depth, size)[1:-1]
    B = np.vstack([np.column_stack([top, 0 * top]), np.column_stack([np.full_like(side, width), side]),
                   np.column_stack([bot[::-1], np.full_like(bot, depth)]), np.column_stack([0 * side, side[::-1]])])     # closed ring
    P = np.vstack([B, poisson_disk(width, depth, size, margin=0.45, seed=seed)])
    for _ in range(smooth):
        ptr, idx = Delaunay(P).vertex_neighbor_vertices
        P = np.vstack([B, [P[idx[ptr[i]:ptr[i + 1]]].mean(axis=0) for i in range(len(B), len(P))]])
    dom = build_domain(survey, wing=wing, depth_factor=1.5)
    P = np.column_stack([P[:, 0] + x0, -P[:, 1]])
    a, b = dom.x_bounds
    zb = dom.z_bounds[0]
    out = np.array([[a, 0.0], [a, zb], [b, zb], [b, 0.0]])
    n, k = len(B), len(P)
    ring = np.column_stack([np.arange(n), (np.arange(n) + 1) % n])
    seg = np.vstack([ring, [[0, k], [k, k + 1], [k + 1, k + 2], [k + 2, k + 3], [k + 3, len(top) - 1]]])
    q = _tri.triangulate({"vertices": np.vstack([P, out]), "segments": seg}, "p")
    mesh = TriMesh(np.ascontiguousarray(q["vertices"].T, float), np.ascontiguousarray(q["triangles"].T))
    return prolong_padding(triangle_parameterization(mesh, dom), survey)
