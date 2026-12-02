# S0 direct-response comparison (development pilot)

Errors are relative response errors, not energy-norm errors. Values average individual model errors, not ensemble outputs.
direct_selected is chosen on validation only. strong_amr is a reference-selected accuracy oracle, excluded from deployment timing; amr10 is a fixed deployable setting.

| Group | Method | Peak error % | Energy error % | Tip-vector error % | Joint <=10% / cases |
| --- | --- | ---: | ---: | ---: | ---: |
| all | direct_selected | 11.51 | 7.14 | 8.11 | 14/48 |
| all | direct_ridge | 11.51 | 7.14 | 8.11 | 14/48 |
| all | direct_mlp | 6.14 | 19.21 | 15.49 | 7/48 |
| all | meshb | 8.37 | 1.19 | 7.46 | 36.6667/48 |
| all | geometry | 21.37 | 0.93 | 13.42 | 0/48 |
| all | amr10 | 20.72 | 0.93 | 6.90 | 0/48 |
| all | strong_amr | 20.49 | 0.91 | 6.80 | 0/48 |
| in_angle_in | direct_selected | 2.80 | 8.55 | 2.66 | 6/12 |
| in_angle_in | direct_ridge | 2.80 | 8.55 | 2.66 | 6/12 |
| in_angle_in | direct_mlp | 3.51 | 7.66 | 2.79 | 7/12 |
| in_angle_in | meshb | 10.09 | 1.54 | 7.03 | 6.66667/12 |
| in_angle_in | geometry | 21.91 | 0.38 | 13.25 | 0/12 |
| in_angle_in | amr10 | 21.81 | 1.27 | 6.61 | 0/12 |
| in_angle_in | strong_amr | 21.10 | 1.21 | 6.34 | 0/12 |
| in_angle_out | direct_selected | 21.86 | 7.45 | 10.14 | 0/12 |
| in_angle_out | direct_ridge | 21.86 | 7.45 | 10.14 | 0/12 |
| in_angle_out | direct_mlp | 8.15 | 29.37 | 20.26 | 0/12 |
| in_angle_out | meshb | 8.77 | 1.00 | 7.76 | 10/12 |
| in_angle_out | geometry | 21.68 | 1.58 | 14.26 | 0/12 |
| in_angle_out | amr10 | 20.48 | 0.65 | 7.26 | 0/12 |
| in_angle_out | strong_amr | 20.37 | 0.66 | 7.23 | 0/12 |
| out_angle_in | direct_selected | 6.43 | 7.68 | 8.98 | 7/12 |
| out_angle_in | direct_ridge | 6.43 | 7.68 | 8.98 | 7/12 |
| out_angle_in | direct_mlp | 4.65 | 11.48 | 17.37 | 0/12 |
| out_angle_in | meshb | 7.37 | 1.12 | 7.22 | 10.6667/12 |
| out_angle_in | geometry | 21.34 | 0.42 | 12.64 | 0/12 |
| out_angle_in | amr10 | 21.61 | 0.94 | 6.59 | 0/12 |
| out_angle_in | strong_amr | 21.56 | 0.95 | 6.54 | 0/12 |
| out_angle_out | direct_selected | 14.94 | 4.88 | 10.67 | 1/12 |
| out_angle_out | direct_ridge | 14.94 | 4.88 | 10.67 | 1/12 |
| out_angle_out | direct_mlp | 8.24 | 28.33 | 21.54 | 0/12 |
| out_angle_out | meshb | 7.27 | 1.09 | 7.83 | 9.33333/12 |
| out_angle_out | geometry | 20.56 | 1.35 | 13.54 | 0/12 |
| out_angle_out | amr10 | 18.96 | 0.84 | 7.12 | 0/12 |
| out_angle_out | strong_amr | 18.92 | 0.83 | 7.07 | 0/12 |

## Preparation and deployment

Recreating training references: 10218.12 task-seconds.
Validation references: 1707.61 task-seconds.
Archived meshb full preparation campaign: 14101.30 summed task-seconds (mixed physics and CUDA learning).
New direct-model candidate fitting: 7.1820 CPU elapsed seconds; pipeline before evaluation: 7.205986599990865 seconds (null means unrecorded in the initial receipt).
Including recorded earlier implementation attempts: 22.2826 CPU fit seconds; this includes every saved candidate, not just the selected model.
Existing-reference reuse generated zero new FEM data; it does not erase the historical reference cost.

| Method | Warm deployment per load case (ms) |
| --- | ---: |
| direct_selected | 0.0514 |
| direct_ridge | 0.0514 |
| direct_mlp | 0.1121 |
| meshb | 3053.9675 |
| geometry | 2868.2430 |
| amr10 | 20127.1950 |

The direct timings are measured in this run. FEM timings are archived concurrent-study task elapsed receipts, not a new controlled serial benchmark.
The cohort was already inspected in earlier studies. This is a small scalar-response baseline, not a comparison against all neural operators.
Preparation break-even is not claimed: compute resource types differ and common per-case accuracy is not guaranteed.
