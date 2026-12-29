# Wildfire timings

The paper reports the mean time for a full regularization path over five runs on one core. For NPDHG and forward-backward splitting, the timing includes the matrix norm used to set the step size.

All benchmark paths use screening. NPDHG and FISTA use adaptive restart. The [shared path driver](../fits/fit_wildfire_path.m) includes screening setup and the NPDHG or FISTA norm calculation in `fit.setupSeconds`. For coordinate descent, `fit.setupSeconds` equals `fit.screeningSetupSeconds`. Each entry in `fit.seconds` includes the stepsize calculations for that solve. The initial pair has zero solve time.

Use `fit.totalSeconds` for the path time. It equals `fit.setupSeconds + sum(fit.seconds)`. It excludes data preparation, construction of the regularization grid, progress messages, group entry calculations and file output. The same fields are saved in `info` in each new `run_info.mat`.

## Run the timing comparison

Set up the [wildfire inputs](../../README.md#run-the-current-wildfire-fits). From the repository root on macOS with MATLAB R2025b, run

```sh
caffeinate -i /Applications/MATLAB_R2025b.app/bin/matlab -singleCompThread -batch "install; run_wildfire_benchmarks"
```

Keep the terminal open and the laptop lid up. The command prevents idle sleep during the batch. On other systems, use the same MATLAB options with the local MATLAB executable and omit `caffeinate -i`.

The [batch](run_wildfire_benchmarks.m) prepares the data once and runs the 50 paths specified in [MaxentSettings](../../MaxentSettings.m) sequentially. Each repetition covers NPDHG and FISTA for the two elastic nets ($\alpha=0.95,0.40$), group lasso and the infinity norm, then coordinate descent for the two elastic nets. Each path starts from the prior and zero coefficients and uses its own warm starts for 140 solves.

Each launch creates a directory under `results/generated/benchmarks/` and prints its path. The name records the repetition count and start time, for example `5_runs_2026-12-28_153313`. The [record names](benchmark_file.m) give the repetition, model and method, for example `run_01_elastic_net_alpha_095_npdhg.mat`. The file `run.log` records the machine, MATLAB version, thread count, progress and failures. Each completed path has a separate MAT file with its seed, parameters, stopping records and timings. After each timed path, [the accuracy check](check_wildfire_fit.m) recomputes the dual objective, the Gibbs error in the 1-norm and the scaled subgradient error on the full data. The field `info.accuracy` records these values and the nonzero features or groups. For each earlier solver on the same model and grid in that repetition, `info.comparisons` records absolute objective differences, probability differences in the 1-norm and the indices where selection differs as a logical mask. The batch releases the probability arrays after the last comparison for the model.

The [timing table](write_wildfire_timings.m) in `timings.csv` gives five path times and their arithmetic mean in seconds for each combination. Each completed path with valid data contributes its time, including paths with unconverged solves. A missing run, invalid data or an execution error causes the batch to fail. A missing or invalid time leaves the corresponding mean undefined.

The log reports convergence separately for each path. The flag `info.atLimit` marks each solve that used its full budget. At the limit, `info.reason` is `solver_test` if the last iterate passed both tests and `iteration_limit_reached` otherwise. The independent residuals are in `info.accuracy.gibbs` and `info.accuracy.subgradient`. The field `info.valid` records whether the solution and timing data are valid. The field `info.passed` additionally requires convergence of every solve and success on every independent check.

The batch [checks the saved records](verify_wildfire_benchmarks.m) against the expected settings, stopping reasons, residuals, timing table and run log.
