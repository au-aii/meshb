# Fixed-time nonlinear design experiment

The mass is dimensionless. A recommendation is marked feasible only when it satisfies the stress cap under both loads and both fine reference levels.

| Sequence | Deadline (s) | Method | Evaluated | Recommended ID | Mass | Independent outcome |
| ---: | ---: | --- | ---: | ---: | ---: | --- |
| 1 | 60 | Geometry | 14 | 700003 | 0.754570 | feasible |
| 1 | 60 | Stress AMR | 2 | 700001 | 0.763815 | violated |
| 1 | 60 | One-shot | 13 | 700003 | 0.754570 | feasible |
| 1 | 180 | Geometry | 42 | 700037 | 0.750975 | feasible |
| 1 | 180 | Stress AMR | 6 | 700003 | 0.754570 | feasible |
| 1 | 180 | One-shot | 40 | 700037 | 0.750975 | feasible |
| 1 | 600 | Geometry | 143 | 700116 | 0.749166 | feasible |
| 1 | 600 | Stress AMR | 20 | 700003 | 0.754570 | feasible |
| 1 | 600 | One-shot | 137 | 700116 | 0.749166 | feasible |
| 2 | 60 | Geometry | 14 | 701008 | 0.754183 | feasible |
| 2 | 60 | Stress AMR | 1 | 701000 | 0.769936 | feasible |
| 2 | 60 | One-shot | 13 | 701008 | 0.754183 | feasible |
| 2 | 180 | Geometry | 43 | 701037 | 0.748616 | feasible |
| 2 | 180 | Stress AMR | 6 | 701003 | 0.756055 | violated |
| 2 | 180 | One-shot | 41 | 701037 | 0.748616 | feasible |
| 2 | 600 | Geometry | 144 | 701037 | 0.748616 | feasible |
| 2 | 600 | Stress AMR | 20 | 701015 | 0.753035 | violated |
| 2 | 600 | One-shot | 138 | 701037 | 0.748616 | feasible |
| 3 | 60 | Geometry | 13 | 702005 | 0.756479 | feasible |
| 3 | 60 | Stress AMR | 2 | 702000 | 0.762008 | feasible |
| 3 | 60 | One-shot | 13 | 702005 | 0.756479 | feasible |
| 3 | 180 | Geometry | 42 | 702036 | 0.752532 | feasible |
| 3 | 180 | Stress AMR | 6 | 702005 | 0.756479 | feasible |
| 3 | 180 | One-shot | 41 | 702036 | 0.752532 | feasible |
| 3 | 600 | Geometry | 143 | 702103 | 0.748677 | violated |
| 3 | 600 | Stress AMR | 20 | 702014 | 0.754215 | feasible |
| 3 | 600 | One-shot | 138 | 702103 | 0.748677 | violated |

## Time to common accuracy

Cumulative time includes all mesh budgets tried. A budget-ceiling time is time spent without reaching the target. Startup is included in the cold time shown for successful trials. Missing time markers in the figure indicate an uncertified reference. The table retains these rows.

| Sequence | Design ID | Method | Outcome | First successful budget | Warm seconds spent | Cold seconds to target |
| ---: | ---: | --- | --- | ---: | ---: | ---: |
| 1 | 700000 | Geometry | budget_ceiling | -- | 48.20 | -- |
| 1 | 700001 | Geometry | budget_ceiling | -- | 52.36 | -- |
| 1 | 700000 | Stress AMR | budget_ceiling | -- | 337.41 | -- |
| 1 | 700001 | Stress AMR | budget_ceiling | -- | 359.46 | -- |
| 1 | 700000 | One-shot | reached | 20000 | 47.84 | 56.79 |
| 1 | 700001 | One-shot | reached | 10000 | 23.59 | 32.55 |
| 2 | 701000 | Geometry | budget_ceiling | -- | 45.13 | -- |
| 2 | 701001 | Geometry | budget_ceiling | -- | 47.61 | -- |
| 2 | 701000 | Stress AMR | budget_ceiling | -- | 328.66 | -- |
| 2 | 701001 | Stress AMR | budget_ceiling | -- | 339.80 | -- |
| 2 | 701000 | One-shot | reached | 10000 | 24.26 | 26.96 |
| 2 | 701001 | One-shot | reached | 10000 | 24.03 | 26.73 |
| 3 | 702000 | Geometry | budget_ceiling | -- | 46.38 | -- |
| 3 | 702001 | Geometry | budget_ceiling | -- | 47.40 | -- |
| 3 | 702000 | Stress AMR | budget_ceiling | -- | 350.39 | -- |
| 3 | 702001 | Stress AMR | budget_ceiling | -- | 358.06 | -- |
| 3 | 702000 | One-shot | reached | 5000 | 7.53 | 10.21 |
| 3 | 702001 | One-shot | reached | 10000 | 21.61 | 24.29 |

## Preparation and recovery

Summed measured preparation work was 3.917 worker-hours.

| Compared with | Matched designs | Mean warm seconds saved | Break-even designs |
| --- | ---: | ---: | ---: |
| Geometry | 0/6 | -- | -- |
| Stress AMR | 0/6 | -- | -- |
