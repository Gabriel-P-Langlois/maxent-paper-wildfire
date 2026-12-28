# Wildfire timings

The paper reports the mean time for a full regularization path over five runs on one core. For NPDHG and forward-backward splitting, the timing includes the matrix norm used to set the step size.

The [shared path driver](../1_fits/fit_wildfire_path.m) records the time for the NPDHG or FISTA norm calculation in `fit.setupSeconds`. Coordinate descent has no norm calculation, so this field is zero. Each entry in `fit.seconds` includes the stepsize calculations for that solve. The initial pair has zero solve time.

Use `fit.totalSeconds` for the path time. It equals `fit.setupSeconds + sum(fit.seconds)`. It excludes data preparation, construction of the regularization grid, progress messages, group entry calculations and file output. The same fields are saved in `info` in each new `run_info.mat`.

## Run the timing comparison

Set up the [wildfire inputs](../../README.md#run-the-current-wildfire-fits). From the repository root on macOS with MATLAB R2025b, run

```sh
caffeinate -i /Applications/MATLAB_R2025b.app/bin/matlab -singleCompThread -batch "addpath('results/2_benchmarks'); run_wildfire_benchmarks"
```

Keep the terminal open and the laptop lid up. The command prevents idle sleep during the batch. On other systems, use the same MATLAB options with the local MATLAB executable and omit `caffeinate -i`.

The [batch](run_wildfire_benchmarks.m) prepares the data once and runs 50 paths sequentially. Each repetition covers NPDHG and FISTA for the two elastic nets ($\alpha=0.95,0.40$), group lasso and the infinity norm, then coordinate descent for the two elastic nets. Each path starts from the prior and zero coefficients and uses its own warm starts for 140 solves.

Each launch prints a new directory under `results/generated/`. The file `run.log` records the machine, MATLAB version, thread count, progress and failures. Each completed path has a separate MAT file with its seed, parameters, stopping records and timings. After each timed path, [the accuracy check](check_wildfire_fit.m) recomputes the dual objective, the Gibbs error in the 1-norm and the scaled subgradient error on the full data. The field `info.accuracy` records these values and the nonzero features or groups. For each earlier solver on the same model and grid in that repetition, `info.comparisons` records absolute objective differences, probability differences in the 1-norm and the indices where selection differs as a logical mask. The batch releases the probability arrays after the last comparison for the model.

The final `timings.csv` gives five path times and their arithmetic mean in seconds for each combination. If a path fails the independent checks or a solver stops without passing both tests, the batch continues, leaves that time and its mean undefined and exits with an error after writing the table.
