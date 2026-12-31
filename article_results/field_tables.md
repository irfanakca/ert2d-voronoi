### Table 3 (long profile), with a five-fold cross-validation that is not part of the article (long profile: four random partitions; six iterations for the long profile, target 2% for Patara)

| line | scheme | unknowns | forward nodes | time s | iterations | RMS % | RMS without weights % | cross-validation RMS % |
|---|---|---|---|---|---|---|---|---|
| long profile | Voronoi | 977 | 13286 | 12.9 | 6 | 3.04 | 3.28 | 4.7 ± 0.6 |
| long profile | Triangular | 978 | 8786 | 9.1 | 6 | 3.02 | 3.26 | 5.0 ± 0.8 |
| long profile | Rectangular | 1008 | 23660 | 27.9 | 6 | 3.12 | 3.38 | 5.3 ± 1.0 |
| A6_10 | Voronoi | 478 | 4814 | 8.9 | 4 | 1.89 | 2.51 | 8.5 ± 2.1 |
| A6_10 | Triangular | 474 | 2986 | 5.5 | 4 | 1.86 | 2.47 | 8.4 ± 2.5 |
| A6_10 | Rectangular | 440 | 7409 | 14.6 | 4 | 1.87 | 2.42 | 8.5 ± 2.8 |
| A6_9 | Voronoi | 478 | 4814 | 12.0 | 4 | 1.91 | 2.66 | 8.1 ± 3.4 |
| A6_9 | Triangular | 474 | 2986 | 7.8 | 4 | 1.90 | 2.61 | 8.2 ± 3.4 |
| A6_9 | Rectangular | 440 | 7409 | 15.7 | 4 | 1.93 | 2.62 | 8.1 ± 3.5 |
| A6_11 | Voronoi | 478 | 4814 | 8.8 | 4 | 1.98 | 2.80 | 8.4 ± 1.9 |
| A6_11 | Triangular | 474 | 2986 | 5.6 | 4 | 1.81 | 2.47 | 8.1 ± 1.9 |
| A6_11 | Rectangular | 440 | 7409 | 15.8 | 4 | 1.83 | 2.49 | 8.4 ± 2.1 |

### Table 4. Surveys, mean over the lines

| survey | scheme | unknowns | mean RMS % | range | lines at target | mean RMS without weights % | mean time s |
|---|---|---|---|---|---|---|---|
| Kelenderis, 20 lines | Voronoi | 559 | 5.08 | 1.85–16.73 | 3 | 5.96 | 20.6 |
| Kelenderis, 20 lines | Triangular | 529 | 5.10 | 1.83–16.78 | 3 | 5.97 | 11.3 |
| Kelenderis, 20 lines | Rectangular | 528 | 5.09 | 1.83–16.72 | 3 | 5.97 | 28.2 |
| Patara A6, 23 lines | Voronoi | 478 | 1.93 | 1.76–2.60 | 22 | 2.41 | 10.8 |
| Patara A6, 23 lines | Triangular | 474 | 1.93 | 1.76–2.52 | 22 | 2.39 | 6.5 |
| Patara A6, 23 lines | Rectangular | 440 | 1.92 | 1.75–2.38 | 22 | 2.38 | 17.0 |

### RMS (%) of every line (iterations)

| survey | line | Voronoi | Triangular | Rectangular |
|---|---|---|---|---|
| kelenderis | 1 | 2.66 (7) | 2.79 (3) | 2.66 (5) |
| kelenderis | 2 | 1.85 (2) | 1.86 (2) | 1.99 (2) |
| kelenderis | 3 | 1.98 (2) | 1.89 (2) | 1.83 (2) |
| kelenderis | 4 | 2.50 (6) | 2.52 (5) | 2.45 (10) |
| kelenderis | 5 | 1.99 (2) | 1.83 (2) | 2.00 (2) |
| kelenderis | 6 | 2.29 (5) | 2.29 (6) | 2.23 (10) |
| kelenderis | 7 | 4.01 (10) | 3.96 (10) | 3.93 (10) |
| kelenderis | 8 | 3.47 (10) | 3.48 (10) | 3.57 (10) |
| kelenderis | 9 | 3.34 (10) | 3.33 (10) | 3.13 (10) |
| kelenderis | 10 | 3.38 (10) | 3.50 (10) | 3.49 (10) |
| kelenderis | 11 | 9.62 (10) | 9.52 (10) | 9.55 (10) |
| kelenderis | 12 | 4.04 (10) | 3.99 (10) | 3.98 (10) |
| kelenderis | 13 | 3.42 (10) | 3.38 (10) | 3.43 (10) |
| kelenderis | 14 | 4.19 (10) | 4.17 (10) | 4.19 (10) |
| kelenderis | 15 | 10.09 (10) | 10.04 (10) | 10.12 (10) |
| kelenderis | 16 | 16.73 (10) | 16.78 (10) | 16.72 (10) |
| kelenderis | 17 | 8.92 (10) | 9.13 (10) | 9.08 (10) |
| kelenderis | 18 | 6.45 (10) | 6.45 (10) | 6.42 (10) |
| kelenderis | 19 | 8.02 (10) | 8.52 (10) | 8.51 (10) |
| kelenderis | 20 | 2.56 (5) | 2.50 (4) | 2.50 (6) |
| patara | 1 | 2.60 (10) | 2.52 (10) | 2.38 (10) |
| patara | 2 | 1.98 (5) | 1.76 (4) | 2.00 (4) |
| patara | 3 | 1.85 (4) | 1.98 (4) | 2.00 (4) |
| patara | 4 | 1.80 (4) | 1.85 (4) | 1.89 (4) |
| patara | 5 | 1.89 (5) | 1.93 (5) | 1.93 (5) |
| patara | 6 | 1.94 (4) | 1.91 (4) | 1.95 (4) |
| patara | 7 | 1.97 (4) | 1.98 (4) | 1.75 (4) |
| patara | 8 | 1.96 (4) | 1.98 (4) | 1.99 (4) |
| patara | 9 | 1.91 (4) | 1.90 (4) | 1.93 (4) |
| patara | 10 | 1.89 (4) | 1.86 (4) | 1.87 (4) |
| patara | 11 | 1.98 (4) | 1.81 (4) | 1.83 (4) |
| patara | 12 | 1.95 (4) | 1.98 (4) | 1.87 (4) |
| patara | 13 | 1.85 (4) | 1.86 (4) | 1.90 (4) |
| patara | 14 | 1.90 (4) | 1.90 (4) | 1.94 (4) |
| patara | 15 | 1.89 (4) | 1.96 (4) | 1.79 (3) |
| patara | 16 | 1.99 (3) | 1.78 (4) | 1.84 (4) |
| patara | 17 | 1.84 (5) | 1.79 (4) | 1.79 (4) |
| patara | 18 | 1.89 (5) | 1.99 (5) | 1.94 (5) |
| patara | 19 | 1.92 (5) | 1.94 (5) | 1.96 (4) |
| patara | 20 | 1.76 (5) | 1.89 (4) | 1.89 (4) |
| patara | 21 | 1.82 (5) | 1.89 (4) | 1.92 (4) |
| patara | 22 | 1.97 (5) | 1.98 (5) | 1.98 (4) |
| patara | 23 | 1.93 (4) | 1.92 (4) | 1.89 (4) |

### Correlation of the depth slices (log10 resistivity)

| survey | depth m | Voronoi–triangular | Voronoi–rectangular | triangular–rectangular |
|---|---|---|---|---|
| kelenderis | 0.5 | 0.997 | 0.994 | 0.996 |
| kelenderis | 1.5 | 0.997 | 0.997 | 0.995 |
| patara | 0.5 | 0.999 | 0.998 | 0.998 |
| patara | 1.5 | 0.999 | 0.995 | 0.996 |
