# Reproducing the fixed-time design experiment

The [registered protocol](https://github.com/au-aii/meshb/issues/20#issuecomment-7251555895) sets the stress limit, geometry and load ranges, candidate sequences, time budgets and matched-accuracy criteria. Use the project Python environment on the measurement machine. The design study and the offline training and independent reference study live in separate output directories.

Measurements used Windows 11 Home build 26300, an Intel Core i7-14700KF (20 cores, 28 logical processors), 32 GB installed memory, and a GeForce RTX 4070 Ti with 12 GB of graphics memory (driver 617.42). The meshb environment used Python 3.13.5, NumPy 2.5.5, SciPy 1.18.1, scikit-fem 12.0.2, Gmsh 4.15.2 and PyTorch 2.11.0+cu128. The mechanical solves use the CPU. The one-shot model used the GPU for its tensor operations.

## Prepare the source checkouts

Use separate checkouts for the archived transfer study and the design code. Set the checkout line-ending policy before populating either working tree. The frozen Windows receipts include SHA-256 hashes of on-disk files. A Windows checkout with CRLF for text reproduces those bytes. An example from PowerShell follows.

```powershell
git clone --config core.autocrlf=true --branch codex/7-nonlinear-transfer https://github.com/au-aii/meshb.git meshb-transfer
git clone --config core.autocrlf=true --branch codex/20-design-study https://github.com/au-aii/meshb.git meshb-design
git -C meshb-transfer checkout --detach 85b960a
Set-Location meshb-transfer
uv sync --frozen --python 3.13.5
uv run python scripts/portable_student3d.py restore-design
$trainingStudy = (Get-Location).Path
$studyPython = Join-Path $trainingStudy '.venv/Scripts/python.exe'
Set-Location ../meshb-design
```

The restore command reconstructs the deployed seed-0 weights from the tracked numeric archive and checks the original fingerprint. The required teacher fields and the completed final study are present in the transfer checkout. Use the same environment for all design commands, for example `& $studyPython scripts/design_benchmark3d.py --study $trainingStudy --out runs/reproduction_d1`. Use the same output directory for certification and reporting. For the supplementary experiment pass it as `--d1 runs/reproduction_d1` and use `--out runs/reproduction_d1b`. The archived output paths below refer to the original measurements.

## Run the experiment

1. Complete the frozen #7 evaluation and its AMBER comparison. Use `--study` to point to the #7 checkout holding the original training labels, fitted checkpoint and all final evidence. D1 checks that all four final groups passed, the physics sources match and the prediction bank and weights match the frozen model.
2. On an otherwise idle measurement machine run `python scripts/design_benchmark3d.py --study <#7 checkout> --out runs/design_d1`. Use one invocation. A lock excludes competing D1 timing processes. It launches a new process for each method and candidate sequence and measures from before process launch. Each candidate receives both fixed loads. The lightest predicted-feasible candidate completed by each deadline can be reconstructed exactly from the trace. A candidate finishing after a deadline is excluded from its recommendation. An interrupted timing series restarts with a new trace, preserving the partial attempt.
3. After all nine timed sequences and the six-plate matched-accuracy measurements, run `python scripts/certify_design3d.py --study <#7 checkout> --out runs/design_d1 --workers 2`. High-resolution scoring is offline. The code verifies the timing traces, reconstructs their recommendations and cross-checks the two finest acceptable reference levels. It records a recommendation as feasible, violated, uncertain or absent. Mean or paired mass differences use only pairs whose recommended designs are both feasible. Counts retain the full denominator of three design sequences.
4. The accuracy table retains every budget and every reference-sensitive or unreached target. Time to target includes previous attempts on the 5,000, 10,000 and 20,000-element ladder. Report warm time per geometry alongside time including process startup and model or evaluator loading. For payback, the numerator is the sum of measured worker durations in supervised data generation, unused and retained teacher candidates, training-only refinement, student fitting and development selection. It is a serialized cost estimate. Parallel elapsed time, historical method R&D, and running the final scientific benchmark are different costs. Recovery is reported only with six matched geometries and positive mean time saved.
5. Run `python scripts/report_design3d.py --study <#7 checkout> --out runs/design_d1`. The report recomputes the original decisions and accuracy statuses, checks them against the saved JSON, and writes the 27 deadline decisions, the 18 common-accuracy attempts and the preparation-cost recovery table to `table.md`. The two-panel `design_results.png` shows all three deadlines and all six common designs.

## Supplementary accuracy ladder

The [prospective D1b extension](https://github.com/au-aii/meshb/issues/20#issuecomment-7253153988) was registered before the primary accuracy or recommendation reference measurements. After completing D1, stop any competing numerical jobs and run `python scripts/extend_design_accuracy3d.py --study <#7 checkout>`. This reconstructs the primary report, keeps all primary successes, and measures 40,000 then 80,000 elements only for designs and methods censored at 20,000 with certified references. Separate processes run each method serially. Both loads and both reference levels must pass all three original error tests. The supplementary warm time retains every original and supplementary attempt. Each process startup is recorded separately. Compare `runs/design_d1b/results.json` with the primary report, including pairs that remain unmeasurable.

To reproduce both tables from the archived measurements without timing new solves, run the following in the design checkout after restoring the transfer checkpoint. The command rechecks recommendations, reference scores, supplementary stopping budgets and cumulative times before writing the two tables and the primary figure.

```powershell
& $studyPython scripts/report_design3d.py --study $trainingStudy --out runs/design_d1 --supplement runs/design_d1b
```

The primary decision and accuracy table is in `runs/design_d1/table.md`. The six-design supplementary table, matched-pair counts and preparation-cost calculation are in `runs/design_d1b/table.md`.

## One further budget on the same six designs (D1c)

Following the 80,000-element results, [issue #47](https://github.com/au-aii/meshb/issues/47) registered one 160,000-element attempt for every unresolved method/design with certified references. The original stopping budgets and results remain in their two tables. The new trial measures each unfinished comparator serially on the same machine. The one-shot timings and every completed comparator row come from the earlier trials.

To verify the new table on another machine, run `python scripts/report_design_payback3d.py` from a checkout containing the three archived result directories. This command uses the Python standard library. It recomputes the accuracy decisions from both loads, both reference files and the measured final stresses, displacement vectors and energies. It adds each additional duration to the corresponding D1b cumulative time, then recomputes the six paired savings and preparation-cost estimate.

To measure the additional solves again on the original machine, prepare the transfer checkout as above, then populate a separate, empty working directory with the frozen experiment files. One way to keep the archived D1c measurements out of the timing checkout is:

```powershell
git clone --no-checkout --config core.autocrlf=true --branch codex/47-design-payback https://github.com/au-aii/meshb.git meshb-d1c-timing
git -C meshb-d1c-timing sparse-checkout set --no-cone '/*' '!/runs/design_d1c/*.json' '!/runs/design_d1c/table.md'
git -C meshb-d1c-timing checkout codex/47-design-payback
Set-Location meshb-d1c-timing
& $studyPython scripts/design_payback3d.py --study $trainingStudy
& $studyPython scripts/report_design_payback3d.py --write
```

The timing driver checks existing row receipts and resumes from completed method/design pairs. Its host fingerprint prevents combining partial rows recorded on different machines. On different hardware, the inherited D1 and D1b seconds must also be remeasured on that hardware for an end-to-end timing comparison. Offline preparation uses the recorded serial worker cost. A reported count is a point estimate for this six-design mix, with each design evaluated under two loads.
