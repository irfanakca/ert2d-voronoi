"""Scattered generators: tiling, electrodes, cell edges on the sides of the model region."""
import numpy as np
import pytest

from ert2d.io.dat_reader import Survey
from ert2d.mesh.scatter import scattered_triangles, scattered_voronoi


class Line:
    electrode_x = np.arange(21.0) * 2.0
    electrode_z = np.zeros(21)
    spacing = 2.0
    z_max = 8.0


@pytest.mark.parametrize("build", [scattered_voronoi, scattered_triangles])
def test_cells_tile_the_model_region(build):
    pm = build(Line(), h0=0.8)
    assert np.isclose(sum(p.area for p in pm.cell_polys), 40.0 * 8.0)
    b = np.array([p.bounds for p in pm.cell_polys])
    assert np.allclose([b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()], [0, -8, 40, 0])
    assert np.allclose(pm.p2[:, pm.elec_nodes].T, np.column_stack([Line.electrode_x, Line.electrode_z]))
    assert sorted(np.concatenate(pm.cell_elements)) == list(range(pm.n_tris))
