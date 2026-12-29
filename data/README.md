# Wildfire inputs

The [manifest](manifest.csv) records byte counts and SHA-256 checksums for the files inspected. Paths are relative to the named project root. For the climate file, the manifest gives the default location. The four rows marked `Recovered` refer to a separate local copy of the 231-point elastic net run at $\alpha=0.95$. They are historical records and are unnecessary for fitting.

## MATLAB fits

The MATLAB fits read two HDF5 files. The [input paths](../wildfire_input_paths.m) use `data/local/` for the climate file unless `local_settings.m` specifies another directory. The prior stays in `data/`.

| File | Use | Source and redistribution |
| --- | --- | --- |
| `clim_fire_freq_12km_w2020_data.h5` | Unscaled predictors, fire counts, months, regions and coordinates | Buch et al., [SMLFire1.0, version 1.0](https://zenodo.org/records/7277980), CC BY 4.0. The unscaled file has MD5 `c93d423a392a8bcf4340c8988f12e879`. |
| `pred_fire_masked_prob_all_mons.h5` | Monthly probabilities for the prior and the introductory map | The authors prepared this [weakly informative prior](pred_fire_masked_prob_all_mons.h5) using separate random forests for the wet and dry seasons, as described in the [paper](https://doi.org/10.3390/e26080691). The file is included in Git. |

Download the [unscaled climate file](https://zenodo.org/records/7277980/files/clim_fire_freq_12km_w2020_data.h5?download=1) to `data/local/` or use the [local directory setting](../README.md#run-the-current-wildfire-fits). Run `verify_wildfire_inputs` in MATLAB from the repository root to check both files.

The [loader](../src/data_processing/prepare_wildfire_data.m) masks missing cells, replaces zeros in the supplied prior and normalizes it. The fits start from this prior. They read feature names from the climate file and define groups in MATLAB. Neither the fits nor the notebook load the older `groups.mat` and `name_features.mat` files.

## Plotting inputs

Start the [notebook](../results/figures/prob_plot_script.ipynb) with `results/figures/` as its working directory. The paths below are relative to the repository root. Cell numbers include Markdown cells. Cell 3 uses the [local Matplotlib settings](../results/figures/plot_params_mpl39.py). The settings use Matplotlib's bundled fonts and Mathtext.

### Fire locations and prior

For the introductory map, download the [1984–2020 WUMI fire list](https://raw.githubusercontent.com/jtbuch/smlfire1.0/a3f2e30ca5928aabdcdda1d30900aefd33a6cf57/data/west_US_fires_1984_2020.txt) and save it as `data/west_US_fires_1984_2020.txt`. Git ignores this file. Cell 8 reads it and the prior included above. The MATLAB fits do not use the text file.

The paper reports accessing WUMI on May 18, 2023. The linked file has 18,646 records and matches the file used by this project byte for byte. [Dryad's WUMI2 release](https://doi.org/10.5061/dryad.sf7m0cg72) contains 21,693 events. Use the linked 18,646-record file to preserve the locations in the original figure.

### Map layers

The local release candidate `maxent-map-data.zip` contains 24 data files, a manifest and source notes. Its size is 66,726,069 bytes and its SHA-256 is `4fd4863e150ae2f62cc2e30e5316478a850977aa1e0ef34b2110eeb7e42b6eed`. Extract it into `data/local/` to create `data/local/maps/`. It contains no wildfire observations.

The Zenodo deposit is pending. To assemble the same map inputs directly, use these sources and locations. The [manifest](manifest.csv) gives the individual filenames and SHA-256 checksums.

1. Cells 12 and 13 use the [US EPA Level III ecoregions](https://www.epa.gov/eco-research/level-iii-and-iv-ecoregions-continental-united-states) with and without state boundaries. Download the seven files in each of the pinned [us_eco_l3](https://github.com/jtbuch/smlfire1.0/tree/a3f2e30ca5928aabdcdda1d30900aefd33a6cf57/data/us_eco_l3) and [us_eco_l3_state_boundaries](https://github.com/jtbuch/smlfire1.0/tree/a3f2e30ca5928aabdcdda1d30900aefd33a6cf57/data/us_eco_l3_state_boundaries) directories. Keep both directory names under `data/local/maps/`. Both layers have `US_L3CODE`. The state layer also has `STATE_NAME`. The original EPA metadata dated April 16, 2013 accompanies each layer. The optional Level IV branch in cell 12 is unused by the paper figures.
2. Download Natural Earth's [land layer](https://naturalearth.s3.amazonaws.com/50m_physical/ne_50m_land.zip) (4.1.0) and [state boundaries](https://naturalearth.s3.amazonaws.com/50m_cultural/ne_50m_admin_1_states_provinces_lakes.zip) (5.1.1) at 1:50 million. Under `data/local/maps/shapefiles/natural_earth/`, extract the land files into `physical/` and the state files into `cultural/`. Keep the `.shp`, `.shx`, `.dbf`, `.prj` and `.cpg` files together. Cell 3 directs Cartopy to these [public domain layers](https://www.naturalearthdata.com/about/terms-of-use/).

## Saved MATLAB inputs

Cell 5 uses the following MAT files to generate monthly NetCDF maps. Cells 23 and 26 also read elastic net coefficients.

| File prefix | Variable | Models that use it |
| --- | --- | --- |
| `reg_path_` | `lambda` | All six fits |
| `p_sol_` | `reshaped_sol_p` | All six fits |
| `threshold_vals_` | `ind_threshold_groups` | Elastic nets and group lasso |
| `w_sol_` | `sol_w` | Elastic nets |

The elastic net filenames use `alpha=0.95`, `alpha=0.4`, `alpha=0.15` or `alpha=0.05`. The other models use `nogl` and `linf`. The suffix is `,min_path=0.05.mat`. The entry point `reproduce_results` saves each fit under `data/generated_data/<model>_<solver>_<grid size>/` inside a new run directory. For example, `nogl_npdhg_141/run_info.mat` stores the grid, iteration counts and stopping reasons for the group lasso fit. The infinity-norm coefficient and threshold filenames retain the original `linf=` prefix before the comma.

Set `run_dir` in cell 3 to the run containing the six 141-point NPDHG fits. Run through cell 23 to regenerate Figures 1–4. Cell 9 writes the 24 NetCDF maps to `pred_fire_prob_dfs/` and the plotting cells write the eight figure files to `figures/`, both under `run_dir`.

## Planned Zenodo release

We plan to deposit the map archive and the six verified 141-point fits in a versioned Zenodo record. The results archive will identify each model, solver and grid and include the MAT files above, iteration counts, stopping reasons, checksums and the Git commit used to generate them. The release README will cite the version DOI, and the record will link back to that commit. Generate intermediate NetCDF maps locally. The WUMI fire list remains a separate download.
