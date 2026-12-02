# Equal accuracy on the same six designs after one further budget

D1 and D1b kept their registered ceilings. D1c was registered after those results and offered 160,000 tetrahedra once to all unresolved rows with certified references. Each design has two loads. Both references must satisfy 10% peak-stress, 10% displacement and 2% energy error.

| Design | Method | Through 80k | Through 160k | First successful budget | Cumulative warm seconds |
|---:|---|---|---|---:|---:|
| 700000 | One-shot | reached | reached | 20000 | 47.84 |
| 700000 | Geometry | reached | reached | 80000 | 203.15 |
| 700000 | Stress-weighted AMR | budget_ceiling | reached | 160000 | 2461.76 |
| 700001 | One-shot | reached | reached | 10000 | 23.59 |
| 700001 | Geometry | reached | reached | 80000 | 207.89 |
| 700001 | Stress-weighted AMR | reached | reached | 40000 | 700.68 |
| 701000 | One-shot | reached | reached | 10000 | 24.26 |
| 701000 | Geometry | reference_sensitive | reached | 160000 | 352.17 |
| 701000 | Stress-weighted AMR | reached | reached | 80000 | 1423.74 |
| 701001 | One-shot | reached | reached | 10000 | 24.03 |
| 701001 | Geometry | reached | reached | 40000 | 96.73 |
| 701001 | Stress-weighted AMR | reached | reached | 40000 | 682.06 |
| 702000 | One-shot | reached | reached | 5000 | 7.53 |
| 702000 | Geometry | reached | reached | 40000 | 94.50 |
| 702000 | Stress-weighted AMR | reached | reached | 40000 | 694.09 |
| 702001 | One-shot | reached | reached | 10000 | 21.61 |
| 702001 | Geometry | reached | reached | 80000 | 201.73 |
| 702001 | Stress-weighted AMR | reached | reached | 80000 | 1445.38 |

Preparation cost: 14,101.30 worker-seconds (3.917 worker-hours).

| Comparator | Matched designs | Mean seconds saved per design | Break-even designs |
|---|---:|---:|---:|
| Geometry | 6/6 | 167.89 | 84 |
| Stress-weighted AMR | 6/6 | 1209.81 | 12 |

Warm time includes every unsuccessful lower-budget attempt. A dash means the six-pair recovery criterion was not met. Any recovery count is an estimate for repeated two-load analyses with this design mix, implementation, and hardware.
