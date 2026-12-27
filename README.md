# maxent-paper-wildfire

MATLAB code for [Efficient first-order algorithms for large-scale, non-smooth maximum entropy models with application to wildfire science](https://arxiv.org/abs/2403.06816) by Gabriel P. Langlois, Jatan Buch, and Jérôme Darbon.

## Solve a two-cell problem

Start MATLAB in the repository root. The [example](examples/maxent_example.m) and [tests](tests/test_maxent.m) use double precision and require no wildfire data. The [installer](install.m) adds the root, source and example directories to the current MATLAB session.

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

The [entry point](reproduce_results.m) checks both files against the byte counts and SHA-256 checksums in the manifest before starting the [fit scripts](results/1_fits/). It logs any failure and stops. Run [`verify_wildfire_inputs`](verify_wildfire_inputs.m) from the repository root to check the inputs without starting a fit.

| Model | Solver | Script |
| --- | --- | --- |
| Elastic net, $\alpha=0.95$ | NPDHG | `script_maxent_en.m` |
| Non-overlapping group lasso | NPDHG | `script_maxent_nogl.m` |
| Infinity norm | FISTA | `script_maxent_inf.m` |

These scripts use the original 231-point path, including the initial pair, with tolerance $10^{-5}$ and a limit of 40,000 iterations per solve. The paper uses six fits on a 141-point path. The full set of fits and timing comparisons remains to be implemented.

Each call creates a new directory under `results/generated/` and prints its path. The directory contains `run.log` and a text copy of each script started, including its settings. A missing input or failed fit stops the run and records the error in the log. Earlier runs remain in their own directories.

The scripts write MAT files in `fullfile(out,'data','generated_data')`. The filename prefixes identify the regularization parameters (`reg_path_`), probabilities with missing cells restored (`p_sol_`), coefficients (`w_sol_`), and first active path column for each group (`threshold_vals_`). A zero index means the group never entered. The [plotting notebook](results/figures/prob_plot_script.ipynb) is separate from the MATLAB run. See the [plotting inputs](data/README.md#plotting-inputs) for the external fire list and map layers and the [saved MATLAB inputs](data/README.md#saved-matlab-inputs) for the files needed to regenerate the figures.
