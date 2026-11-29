# Final nonlinear transfer measurements

Means and two-sided 95% percentile intervals resample physical plates within each group. The three fitted models are averaged within a plate. Differences are percentage points.

| Shape / load band | Valid plates | Strong AMR peak error (%) | One-shot peak error (%) | AMR minus one-shot (pp), 95% CI | Margin above reference threshold (pp), 95% CI | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| in_angle_in | 12/12 | 21.10 | 10.09 | 11.02 [9.11, 12.75] | 8.80 [6.97, 10.51] | pass |
| in_angle_out | 12/12 | 20.37 | 8.77 | 11.60 [9.70, 13.52] | 9.41 [7.51, 11.34] | pass |
| out_angle_in | 12/12 | 21.56 | 7.37 | 14.19 [12.44, 15.93] | 12.06 [10.27, 13.83] | pass |
| out_angle_out | 12/12 | 18.92 | 7.27 | 11.65 [9.19, 13.67] | 9.42 [7.01, 11.38] | pass |

| Shape / load band | AMR-label minus scored-label error (pp) | Displacement penalty (pp) | Energy penalty (pp) | Wrong-load minus correct-load error (pp) | AMBER minus one-shot (pp), 95% CI | AMBER paired plates |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| in_angle_in | 11.25 | 0.68 | 0.33 | 8.61 | 3.71 [2.71, 4.73] | 12/12 |
| in_angle_out | 12.42 | 0.52 | 0.34 | 8.31 | 7.45 [6.27, 8.77] | 12/12 |
| out_angle_in | 11.74 | 0.68 | 0.18 | 9.68 | 9.78 [8.43, 11.34] | 12/12 |
| out_angle_out | 10.70 | 0.76 | 0.26 | 9.60 | 10.10 [6.50, 13.22] | 12/12 |

Mean budgets across paired plates. Model seeds are averaged within each plate.

| Group | Method | Plates | Tetrahedra | Displacement DOFs |
| --- | --- | ---: | ---: | ---: |
| in_angle_in | uniform | 12 | 4,864.6 | 4,044.0 |
| in_angle_in | geometry | 12 | 4,878.1 | 4,029.5 |
| in_angle_in | amr0 | 12 | 4,950.2 | 4,168.5 |
| in_angle_in | amr3 | 12 | 4,961.6 | 4,236.0 |
| in_angle_in | amr10 | 12 | 4,937.6 | 4,253.5 |
| in_angle_in | strong_amr | 12 | 4,956.6 | 4,255.5 |
| in_angle_in | student_amr | 12 | 4,943.1 | 4,250.2 |
| in_angle_in | student_improved | 12 | 4,906.8 | 4,350.7 |
| in_angle_in | amber | 12 | 4,910.1 | 4,339.8 |
| in_angle_out | uniform | 12 | 4,864.6 | 4,044.0 |
| in_angle_out | geometry | 12 | 4,878.1 | 4,029.5 |
| in_angle_out | amr0 | 12 | 4,899.8 | 4,126.0 |
| in_angle_out | amr3 | 12 | 4,941.8 | 4,225.0 |
| in_angle_out | amr10 | 12 | 4,950.5 | 4,265.2 |
| in_angle_out | strong_amr | 12 | 4,942.1 | 4,256.5 |
| in_angle_out | student_amr | 12 | 4,949.3 | 4,255.7 |
| in_angle_out | student_improved | 12 | 4,955.4 | 4,367.2 |
| in_angle_out | amber | 12 | 4,965.6 | 4,407.6 |
| out_angle_in | uniform | 12 | 4,862.4 | 4,040.0 |
| out_angle_in | geometry | 12 | 4,924.7 | 4,024.8 |
| out_angle_in | amr0 | 12 | 4,904.8 | 4,134.2 |
| out_angle_in | amr3 | 12 | 4,943.0 | 4,225.0 |
| out_angle_in | amr10 | 12 | 4,954.7 | 4,264.5 |
| out_angle_in | strong_amr | 12 | 4,945.9 | 4,254.2 |
| out_angle_in | student_amr | 12 | 4,937.7 | 4,216.7 |
| out_angle_in | student_improved | 12 | 4,944.8 | 4,314.4 |
| out_angle_in | amber | 12 | 4,924.2 | 4,350.2 |
| out_angle_out | uniform | 12 | 4,862.4 | 4,040.0 |
| out_angle_out | geometry | 12 | 4,924.7 | 4,024.8 |
| out_angle_out | amr0 | 12 | 4,936.0 | 4,144.8 |
| out_angle_out | amr3 | 12 | 4,966.8 | 4,234.0 |
| out_angle_out | amr10 | 12 | 4,936.7 | 4,243.5 |
| out_angle_out | strong_amr | 12 | 4,938.5 | 4,239.8 |
| out_angle_out | student_amr | 12 | 4,910.7 | 4,196.0 |
| out_angle_out | student_improved | 12 | 4,941.6 | 4,302.1 |
| out_angle_out | amber | 12 | 4,952.8 | 4,371.3 |
