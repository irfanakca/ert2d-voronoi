# ert2d – 2D DC resistivity forward modelling and inversion with Voronoi cells

`ert2d` solves the 2.5-D DC resistivity forward problem with finite elements and inverts apparent-resistivity data
with an Occam-type Gauss–Newton scheme. The model can be parameterized with

* **Voronoi cells** derived from the finite-element mesh (the mesh nodes are the generators; the cell boundaries are
  triangulated again to give the forward mesh),
* **triangles** (every element of the mesh is a parameter), or
* a **rectangular block grid**,

all inverted with the same forward solver, Jacobian, inversion driver and smoothness functional
(`ERT_REG=energy`: a finite-volume gradient energy `mᵀLm` with link weights `L_ij / d_ij`).
The code accompanies the article *A Voronoi parameterization derived from the finite-element mesh for 2D DC resistivity
inversion* (Akca and Öztürk Akca).

## Ready-to-run program for Windows

`ert2d` is the Python code of the article. To invert your own data in a graphical interface, download **ELRIS2D_Web**:

**[Download ELRIS2D_Web.exe](https://github.com/irfanakca/ELRIS2D_Web/releases/latest/download/ELRIS2D_Web.exe)** (one file, about 55 MB; no installation and no Python needed)

It offers rectangular, triangular and Voronoi cells and an English and a Turkish interface; see its
[repository](https://github.com/irfanakca/ELRIS2D_Web) for other systems. Its forward solution uses a structured finite-element
mesh, so its results are not identical to those of `ert2d`.

## Install

Python ≥ 3.10.

```bash
python -m venv .venv
.venv/bin/pip install -e ".[dev]"        # Windows: .venv\Scripts\pip install -e ".[dev]"
python -m pytest -q
```

## Quick start

```python
from ert2d.io.dat_reader import read_dat       # RES2DINV-style .dat
from ert2d.mesh import build_param_mesh
from ert2d.inversion import invert

survey = read_dat("sample_data/synthetic_ws.dat")
pm = build_param_mesh(survey, kind="voronoi")  # or "triangle", "rect"
result = invert(survey, pm, max_iter=12)
print(result.misfit)
```

Forward modelling and inversion of a synthetic model with all three parameterizations:

```bash
python examples/01_forward_and_inversion.py
```

## Forward solution

The potentials are computed with nine wavenumbers on a mesh that is refined around the electrodes and extended beyond the
model (`ert2d/fem/space25d.py`); `tests/test_space25d.py` checks them against analytical solutions (vertical contact, layer
over a half-space). Version 0.1 used a single wavenumber; `ERT_FORWARD=matlab` restores that behaviour.

## Reproducing the results of the article

`OUT` is any folder for the results. The full set takes several hours on a workstation; finished jobs are kept, so a run can be continued.

| Command | Content |
| --- | --- |
| `python scripts/paper_tables.py run --out OUT/tables`, then `tables` instead of `run` | synthetic models, known boundary, checkerboard (Figure 7, Tables 1, 2, S1-S3); with `--data-weights none --out OUT/tables_unweighted`: Table S4 |
| `python scripts/paper_figures.py run --base OUT`, then `plot` | mesh and local refinement; synthetic figures |
| `python scripts/paper_field.py run --base OUT`, then `tables`, `plot` | long profile, Patara and Kelenderis (Figures 11-13, S4, Tables 3, 4), and a cross-validation that is not part of the article |
| `python scripts/review_tests.py run --out OUT/review --base OUT`, then `report` | random models, diagonal links, noise levels and arrays, generator positions, centre nodes (Tables S8-S10) |
| `python scripts/operator_tests.py --base OUT --out OUT/review` | convergence of the smoothness operator, point spread (Tables S6, S7) |
| `python scripts/review_figures.py --base OUT --out OUT/figs` | Figures S5-S9 |
| `python scripts/forward_accuracy.py OUT`, `python scripts/run_times.py OUT`, `python scripts/run_times_profile.py OUT` | forward accuracy (Table S5), inversion times |

The long profile (Figure 11, Table 3) uses scattered generators (`ert2d/mesh/scatter.py`) and a fixed sequence of
regularization parameters (`lambda_mode="cool"`: starting value 0.3 and factor 0.4 per iteration, six iterations; the code minimizes with `2 lambda`,
so that the starting value is 0.6 in the notation of the article). Five readings are excluded (`PROFILE["drop"]` in `scripts/paper_field.py`).

Settings of all other inversions: at most 10 iterations, target RMS equal to the noise level (2% for the field data), weights of
Equation 5, geometric smoothing weights, starting model equal to the geometric mean of the data. The other scripts are used by these or are earlier versions of the tests.

## Data and results

| Folder | Content |
| --- | --- |
| `data/kelenderis` | 20 parallel lines k1-k20 (Wenner-Schlumberger, 25 electrodes at 1.25 m, line spacing 1.25 m), RES2DINV format |
| `data/patara` | 23 parallel lines A6_01-A6_23 (Wenner-Schlumberger, 23 electrodes at 1 m, line spacing 1 m), RES2DINV format |
| `data/long_profile` | long profile, central-western Anatolia, exploration for mineral water (Wenner, 64 electrodes at 10 m, 616 readings), RES2DINV format |
| `data/synthetic` | one table per model: electrode positions (m), noise-free and noisy apparent resistivities (ohm m); the column name gives the seed of the noise; `random_models.json` holds the geometry of the 60 random models; `cb3`, `cb2` are the checkerboards with 3 m and 2 m high tiles, `s` marks the shifted ones |
| `article_results` | the numbers behind the tables and figures; `field_models.json` holds calculated data and resistivities of all field inversions (cell outlines are given with line 1, they are the same for all lines of a survey); `figures` holds Figures 6-13 and S1-S9 |

The field data contain no repeated or reciprocal readings, so no measured uncertainties are available. Figure S10 is not included, because it contains published depth slices of a ground-penetrating radar survey (Akca and Gölebatmaz, 2021, doi:10.1016/j.jappgeo.2020.104237).

## Layout

```
ert2d/io          data reader (.dat), results
ert2d/mesh        domain, triangulation (Triangle), Voronoi / triangular / rectangular parameterizations
ert2d/fem         shape functions, assembly, forward solver, sensitivity (Jacobian by reciprocity)
ert2d/inversion   data weights, smoothness operators, Occam update, iteration driver
ert2d/viz         sections and diagnostic figures
ert2d/gui         optional PySide6 interface (pip install -e ".[gui]")
scripts/          experiments of the article
data/             field and synthetic data of the article
article_results/  numerical results of the article
sample_data/      small synthetic data sets
tests/            unit tests
```

## License

MIT (see `LICENSE`). If you use the code, please cite the article (see `CITATION.cff`).
