<h1 align="center"><img align="left" src="docs/maxent-wildfire-logo.png" width="80" alt="MaxEnt wildfire logo">Accelerated First-Order Algorithms for<br> Large-Scale Maximum Entropy Models</h1>

<p align="center">
  <a href="https://www.mdpi.com/1099-4300/26/8/691"><img src="https://img.shields.io/badge/Journal-Entropy-572080" alt="Journal: Entropy"></a>
  <a href="https://doi.org/10.3390/e26080691"><img src="https://img.shields.io/badge/DOI-10.3390%2Fe26080691-8E2868" alt="DOI: 10.3390/e26080691"></a>
  <a href="#install-and-run-the-example"><img src="https://img.shields.io/badge/MATLAB-R2025b-BF334C" alt="Tested with MATLAB R2025b"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-B74A12" alt="License: MIT"></a>
</p>

This MATLAB code implements the accelerated nonlinear primal–dual hybrid gradient (NPDHG) algorithms we developed for fitting large-scale, nonsmooth maximum entropy (MaxEnt) models. Each iteration uses the Kullback–Leibler divergence to update the probability distribution and a proximal step to update the model coefficients.

We use these algorithms to estimate how the probability of wildfire occurrence varies across the western United States. We combine fire records from 1984 to 2020 with data on climate, vegetation, topography, and human activity.

[Paper](https://doi.org/10.3390/e26080691) ([arXiv](https://arxiv.org/abs/2403.06816)) · [Installation](#install-and-run-the-example) · [Example](examples/maxent_example.m) · [Wildfire experiments](#download-the-wildfire-data) · [Benchmarks](#run-the-benchmarks) · [Figures and tables](#regenerate-the-paper-figures-and-tables) · [Citation](#citation)

<p align="center">
  <img src="docs/elastic_net_alpha_095.png" width="480" alt="Four maps of the western United States show greater spatial variation in fitted fire probability relative to the prior as regularization decreases.">
</p>

<p align="center"><em>Elastic net maps from Figure 2 (α = 0.95). Lighter colors indicate higher mean fire probability relative to the prior.</em></p>

## Reproduce the results

- [Download the wildfire data](#download-the-wildfire-data), then [fit the models](#run-the-wildfire-fits) and [run the benchmarks](#run-the-benchmarks) in MATLAB.
- In Python, [regenerate Figures 1–4 and Tables 1–2](#regenerate-the-paper-figures-and-tables) from the archived results without running MATLAB or downloading the 3.7 GB climate file.

## Install and run the example

Run the commands below from the repository root. The MATLAB [example](examples/maxent_example.m) and [tests](tests/test_maxent.m) use double precision and require no wildfire data. Python is needed for the [figures and tables](#regenerate-the-paper-figures-and-tables).

In MATLAB, run [`install`](install.m) once per session to add the source and example directories to the path. Then solve the two-cell problem.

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

The example starts NPDHG with zero coefficients and the prior probabilities. The two features form the identity matrix. The fitted coefficients cancel the prior log odds, so the prior probabilities 0.4 and 0.6 become equal. The tests check the analytical solution, proximal operators, stopping rules, and indexing along a regularization path.

```matlab
install
assertSuccess(runtests('tests'))
```

## MaxEnt problem

Let $A$ be the $n\times m$ matrix with row $j$ equal to $\Phi(j)^\top$. Let $p_{\mathrm{prior}}$ be a positive prior on the $n$ cells and let $E_d$ be the empirical mean of the features. For $t\gt 0$ and penalty $H$, the [solvers](src/optimization_algorithms/) address the dual problem

$$
\max_{w\in\mathbb R^m}\left\lbrace
\langle w,E_d\rangle-tH(w)-
\log\left(\sum_{j=1}^n p_{\mathrm{prior}}(j)\exp((Aw)_j)\right)
\right\rbrace.
$$

The corresponding probabilities are proportional to $p_{\mathrm{prior}}(j)\exp((Aw)_j)$. The example uses the elastic net penalty $H(w)=\alpha\lVert w\rVert_1+(1-\alpha)\lVert w\rVert_2^2/2$ with $\alpha=0.15$ and $t=1$. The solvers also support the non-overlapping group lasso and the infinity norm.

## Download the wildfire data

The [data guide](docs/wildfire-data.md) describes the monthly fire counts, 35 predictors and region codes for 1984–2020. The [standalone MATLAB example](examples/read_wildfire_months.m) reads any or all of the 444 months from the unscaled file without running MaxEnt. See the [extraction instructions](docs/wildfire-data.md#read-the-data-in-matlab) after downloading the file.

The fits and benchmarks use two HDF5 files. The repository includes the [monthly prior](data/pred_fire_masked_prob_all_mons.h5). Download the [unscaled climate and fire data](https://zenodo.org/records/7277980/files/clim_fire_freq_12km_w2020_data.h5?download=1) (3.7 GB) from [SMLFire1.0](https://zenodo.org/records/7277980) into `data/local/`. From a terminal, run

```sh
mkdir -p data/local
curl -fL -o data/local/clim_fire_freq_12km_w2020_data.h5 \
  'https://zenodo.org/records/7277980/files/clim_fire_freq_12km_w2020_data.h5?download=1'
```

If you already have the unscaled file elsewhere, skip the download. Create `local_settings.m` in the repository root and set `dataDir` to its directory, for example `dataDir = '../wildfire-data';`. The [input resolver](wildfire_input_paths.m) accepts an absolute path or a path relative to the repository root. Git ignores this setting.

Run [`verify_wildfire_inputs`](verify_wildfire_inputs.m) in MATLAB to check both files without starting a fit. The [manifest](data/manifest.csv) lists input paths, sources, versions, byte counts and SHA-256 checksums. MATLAB checks the sizes and checksums of both HDF5 files before fitting.

## Run the wildfire fits

In MATLAB, run

```matlab
out = reproduce_results;
```

The [entry point](reproduce_results.m) calls the [loader](src/data_processing/prepare_wildfire_data.m) once for the three [fit drivers](src/wildfire/). It logs any failure and stops.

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

Each call to `reproduce_results` creates a dated directory under `results/fits/` and prints its path. The name records the solver, grid size and start time, for example `npdhg_141_2026-12-27_102136`. A numeric suffix distinguishes runs started in the same second. The directory contains `run.log`, text snapshots in `source/` and one subdirectory per model. Each model directory holds the regularization path, probabilities, coefficients, group entries and run information in separate [MAT files](src/wildfire/save_wildfire_fit.m).

## Run the benchmarks

For the [timing comparison](src/benchmarks/README.md), start MATLAB with `-singleCompThread` and run

```matlab
install
out = run_wildfire_benchmarks;
```

The benchmark saves the path records, log and `timings.csv` in a dated directory under `results/benchmarks/`. The [shared settings](MaxentSettings.m) specify the grid, tolerance, iteration limit and repetition count.

## Regenerate the paper figures and tables

The [results directory](results/) contains the figures, tables, fit records and benchmarks. You can regenerate Tables 1–2 directly from these files. To regenerate Figures 1–4 without running MATLAB, download `maxent-wildfire-results.zip` and `maxent-wildfire-results.zip.sha256` from the [GitHub release](https://github.com/Gabriel-P-Langlois/MaxEntWildfire/releases) for your version. Save both files in the repository root. On macOS or Linux, verify the SHA-256 checksum and extract the archive there.

```sh
shasum -a 256 -c maxent-wildfire-results.zip.sha256 && unzip -n maxent-wildfire-results.zip
```

The archive adds one `probabilities.mat` file to each of the six model directories under `results/fits/`. The `-n` option preserves existing files. The [figure script](src/postprocessing/generate_figures.py) reads the fits. The [table script](src/postprocessing/generate_tables.py) reads the saved coefficients, [feature index](data/features.csv) and benchmark timings. Neither script needs the 3.7 GB climate file.

The [Python dependencies](requirements.txt) were tested with Python 3.12. From a terminal on macOS or Linux, run

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For the figures, the [download script](src/postprocessing/download_plot_data.py) verifies the included [1984–2020 fire list](data/west_US_fires_1984_2020.txt) and downloads the [EPA Level III ecoregions](https://www.epa.gov/eco-research/level-iii-and-iv-ecoregions-continental-united-states) and [Natural Earth](https://www.naturalearthdata.com/) layers in `data/local/maps/`. It checks new and existing files against the manifest. The tables need no map data.

```sh
python src/postprocessing/download_plot_data.py
python src/postprocessing/generate_figures.py
python src/postprocessing/generate_tables.py
```

With multiple runs, pass `--fits PATH` to select a fit directory and `--benchmarks PATH` to select a benchmark directory for the tables. The [notebook](src/postprocessing/wildfire_figures.ipynb) calls the same plotting functions. Pass the fit directory to `select_fits` in cell 3 to choose a run.

The scripts write Figures 1–4 to `results/figures/`, monthly maps to `results/figures/netcdf/` and Tables 1–2 to `results/tables/`. Regenerating the figures and tables replaces the previous exports. The MAT files and timing CSV remain unchanged. The two LaTeX tables use `booktabs`.

The [comparison](docs/manuscript-comparison.md) with the [published paper](https://doi.org/10.3390/e26080691) details differences in solver parameters, stopping criteria, Figure 4, and benchmark timings.

## Citation

If you use this code, please cite our paper.

Provencher Langlois, G.; Buch, J.; Darbon, J. Efficient First-Order Algorithms for Large-Scale, Non-Smooth Maximum Entropy Models with Application to Wildfire Science. *Entropy* **2024**, *26*, 691. [https://doi.org/10.3390/e26080691](https://doi.org/10.3390/e26080691)

```bibtex
@article{Langlois2024MaxEnt,
  author  = {Provencher Langlois, Gabriel and Buch, Jatan and Darbon, J{\'e}r{\^o}me},
  title   = {Efficient First-Order Algorithms for Large-Scale, Non-Smooth Maximum Entropy Models with Application to Wildfire Science},
  journal = {Entropy},
  year    = {2024},
  volume  = {26},
  number  = {8},
  pages   = {691},
  doi     = {10.3390/e26080691}
}
```

## License

The [MIT License](LICENSE) covers the original code and documentation by Gabriel P. Langlois and Jatan Buch. They jointly developed the [monthly prior](data/pred_fire_masked_prob_all_mons.h5). Each archived fit starts from the normalized prior.

The [manifest](data/manifest.csv) lists the sources and terms for the input data. Buch et al. released [SMLFire1.0](https://zenodo.org/records/7277980) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
