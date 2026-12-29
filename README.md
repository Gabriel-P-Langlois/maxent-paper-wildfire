# maxent-paper-wildfire

MATLAB code for [Efficient first-order algorithms for large-scale, non-smooth maximum entropy models with application to wildfire science](https://arxiv.org/abs/2403.06816) by Gabriel P. Langlois, Jatan Buch, and Jérôme Darbon.

## Solve a two-cell problem

Start MATLAB in the repository root. The [example](examples/maxent_example.m) and [tests](tests/test_maxent.m) use double precision and require no wildfire data. The [installer](install.m) adds the root, source, example, fitting and benchmark directories to the current MATLAB session.

```matlab
install
[w,p] = maxent_example;
disp([w p])
```

With MATLAB's short display format, the expected coefficients and probabilities are

```text
    0.2027    0.5000
   -0.2027    0.5000
```

The example starts FISTA at zero. The two features form the identity matrix. The fitted coefficients cancel the prior log odds, so the prior probabilities 0.4 and 0.6 become equal. The tests check the analytical solution, proximal operators, stopping rules, and indexing along a regularization path.

```matlab
install
assertSuccess(runtests('tests'))
```

## MaxEnt problem

Let $A$ be the $n\times m$ matrix with row $j$ equal to $\Phi(j)^\top$. Let $p_{\mathrm{prior}}$ be a positive prior on the $n$ cells and let $E_d$ be the empirical mean of the features. For $t>0$ and penalty $H$, the [solvers](src/optimization_algorithms/) address the dual problem

$$
\max_{w\in\mathbb R^m}\left\{
\langle w,E_d\rangle-tH(w)-
\log\left(\sum_{j=1}^n p_{\mathrm{prior}}(j)\exp((Aw)_j)\right)
\right\}.
$$

The corresponding probabilities are proportional to $p_{\mathrm{prior}}(j)\exp((Aw)_j)$. The example uses the elastic net penalty $H(w)=\alpha\|w\|_1+(1-\alpha)\|w\|_2^2/2$ with $\alpha=0.15$ and $t=1$. The solvers also support the non-overlapping group lasso and the infinity norm.

## Run the current wildfire fits

The [input inventory](data/README.md) and [manifest](data/manifest.csv) list sources, file sizes and checksums.

1. Download `clim_fire_freq_12km_w2020_data.h5` from [Zenodo record 7277980](https://zenodo.org/records/7277980). Create `data/local/` and put the unscaled file there. If you already have the file, create `local_settings.m` in the repository root with a line such as `dataDir = '../wildfire-data';`. Use an absolute path or a path relative to the repository root. Git ignores this setting.
2. Keep the supplied prior at [data/pred_fire_masked_prob_all_mons.h5](data/pred_fire_masked_prob_all_mons.h5). The [loader](src/data_processing/prepare_wildfire_data.m) reads one year at a time and converts the inputs to double before combining them.
3. From the repository root in MATLAB, run

```matlab
out = reproduce_results;
```

The [entry point](reproduce_results.m) checks both files against the byte counts and SHA-256 checksums in the manifest and prepares the data once for the three [fit drivers](results/fits/). It logs any failure and stops. Run [`verify_wildfire_inputs`](verify_wildfire_inputs.m) from the repository root to check the inputs without starting a fit.

| Model | Solver | Driver |
| --- | --- | --- |
| Elastic net, $\alpha=0.95, 0.40, 0.15, 0.05$ | NPDHG | `script_maxent_en.m` |
| Non-overlapping group lasso | NPDHG | `script_maxent_nogl.m` |
| Infinity norm | NPDHG | `script_maxent_inf.m` |

These drivers use the paper's [141-point path](MaxentSettings.m), including the initial pair, with tolerance $10^{-5}$ and a limit of 50,000 iterations per solve. The normalized parameter decreases from 1 to 0.50 in steps of 0.01 and then to 0.05 in steps of 0.005. The entry point runs the six fits in the order shown. Each solve starts from the preceding coefficient vector.

To call a driver directly, run the following from the repository root. This example returns the initial pair and two warm starts in memory.

```matlab
install
[D,reg_path] = wildfire_fit_inputs;
fit = script_maxent_en(D,reg_path(1:3),'npdhg',0.95);
```

The group lasso and infinity-norm drivers take the first three arguments. All three accept `'npdhg'` or `'fista'`. The elastic net also accepts `'cdescent'`. Each column of `fit.w` and `fit.p` corresponds to one entry of `fit.lambda`. The first column contains zero coefficients and the prior. The vector `fit.iterations` starts with zero. The entries of `fit.reason` are `initial_pair`, `solver_test` or `iteration_limit_reached`. The log marks each solve that reaches 50,000 iterations. The corresponding entry of `fit.atLimit` is true even if the final iterate passes the test.

Each call to `reproduce_results` creates a dated directory under `results/generated/fits/` and prints its path. The name records the solver, grid size and start time, for example `npdhg_141_2026-12-27_102136`. A numeric suffix distinguishes runs started in the same second. The directory contains `run.log`, source snapshots in `source/` and one [subdirectory per model](data/README.md#saved-matlab-inputs). A failed fit stops the run. Earlier runs remain in their own directories.

For the [timing comparison](results/benchmarks/README.md), run `install` and then `run_wildfire_benchmarks` in a single-threaded MATLAB session. The benchmark saves its records under `results/generated/benchmarks/`. The [shared settings](MaxentSettings.m) specify the grid, tolerance, iteration limit and repetition count.

## Regenerate the paper figures and tables

Use the saved fits and benchmark records. The [figure script](results/figures/generate_figures.py) also needs the [map layers, prior and fire list](data/README.md#plotting-inputs). The [table script](results/tables/generate_tables.py) reads the saved coefficient paths and `timings.csv`. Both scripts run from the repository root.

```sh
python3 results/figures/generate_figures.py
python3 results/tables/generate_tables.py
```

With multiple runs, pass `--fits PATH` to select a fit directory and `--benchmarks PATH` to select a benchmark directory for the tables. The scripts use the unique run of each requested type by default. The [notebook](results/figures/wildfire_figures.ipynb) calls the same plotting functions.

The scripts write Figures 1–4 to `results/generated/figures/` and Tables 1–2 to `results/generated/tables/`. Regenerating the figures and tables replaces the previous exports. The MAT files and timing CSV remain unchanged. The two LaTeX tables use `booktabs`.

## Comparison with the December 26, 2026 manuscript

For linear NPDHG, Section 5.3 gives $\gamma_{H^*}=1-\alpha$ for the elastic net. This is the strong convexity constant of $H$. The [solver](src/optimization_algorithms/solve_maxent.m#L18) uses the smoothness constant of $H^*$ in equation (19), namely $\gamma_{H^*}=1/(1-\alpha)$. Thus $\sigma=\tau/[t(1-\alpha)]$ for $\alpha=0.40,0.15,0.05$.

The group lasso stopping inequality in Section 5.3 omits the factor $\sqrt{m_g}$ in equation (23). For a group of size $m_g$, the [code](src/optimization_algorithms/convergence_criteria/convergence_criterion_nogl.m#L22) divides the feature discrepancy by $t\sqrt{m_g}$ and checks the direction of each nonzero block. For all three penalties, the [solvers](src/optimization_algorithms/convergence_criteria/) check both the scaled subgradient error and the Gibbs probability error in the 1-norm against $10^{-5}$.

The original PDF of Figure 4 contains 231 points per panel. The [notebook](results/figures/wildfire_figures.ipynb) uses the 141 points specified in Section 5.3. All 564 coefficient counts at shared points agree. The notebook converts MATLAB indices to Python indices and marks the first nonzero coefficient in each group. Sixteen of the 20 dashed lines differ in position from the original. The order of group entry is unchanged.

The [five-run benchmark](results/benchmarks/README.md) used one MATLAB thread on an Apple M3. The authors measured the times in Table 1 on one Intel Core i7-10750H core. NPDHG had the lowest mean path time for all four models in both comparisons. Nine of the ten means decreased. For the infinity norm, the NPDHG mean increased from 289.98 to 625.76 seconds. For the same model, the forward-backward mean decreased from 2534.65 to 1301.29 seconds. The ratio of forward-backward time to NPDHG time fell from 8.74 to 2.08. These runs do not isolate the cause of the change.
