# Wildfire inputs

The [manifest](manifest.csv) records byte counts and SHA-256 checksums for the files inspected. Paths are relative to the named project root. For the climate file, the manifest gives the default location.

## MATLAB fits

The MATLAB fits read two HDF5 files. The [input paths](../wildfire_input_paths.m) use `data/local/` for the climate file unless `local_settings.m` specifies another directory. The prior stays in `data/`.

| File | Use | Source and redistribution |
| --- | --- | --- |
| `clim_fire_freq_12km_w2020_data.h5` | Unscaled predictors, fire counts, months, regions and coordinates | Buch et al., [SMLFire1.0, version 1.0](https://zenodo.org/records/7277980), CC BY 4.0. The unscaled file has MD5 `c93d423a392a8bcf4340c8988f12e879`. |
| `pred_fire_masked_prob_all_mons.h5` | Monthly probabilities for the prior and the introductory map | The authors prepared this [weakly informative prior](pred_fire_masked_prob_all_mons.h5) using separate random forests for the wet and dry seasons, as described in the [paper](https://doi.org/10.3390/e26080691). The file is included in Git. |

Download the [unscaled climate file](https://zenodo.org/records/7277980/files/clim_fire_freq_12km_w2020_data.h5?download=1) to `data/local/` or use the [local directory setting](../README.md#run-the-current-wildfire-fits). Run `verify_wildfire_inputs` in MATLAB from the repository root to check both files.

The [loader](../src/data_processing/prepare_wildfire_data.m) masks missing cells, replaces zeros in the supplied prior and normalizes it. The fits start from this prior. They read feature names from the climate file and define groups in MATLAB.

## Plotting inputs

Run the [figure script](../results/figures/generate_figures.py) from the repository root or open the [notebook](../results/figures/wildfire_figures.ipynb) in `results/figures/`. The script uses NumPy, SciPy, pandas, PyTables, GeoPandas, Cartopy, pyproj, xarray, netCDF4, Matplotlib and tqdm. The [plot settings](../results/figures/plot_settings.py) use Matplotlib's bundled fonts and Mathtext.

### Fire locations and prior

For the introductory map, download the [1984–2020 WUMI fire list](https://raw.githubusercontent.com/jtbuch/smlfire1.0/a3f2e30ca5928aabdcdda1d30900aefd33a6cf57/data/west_US_fires_1984_2020.txt) and save it as `data/west_US_fires_1984_2020.txt`. Git ignores this file. The figure script reads it and the prior included above. The MATLAB fits do not use the text file.

The paper reports accessing WUMI on May 18, 2023. The linked file has 18,646 records and matches the file used by this project byte for byte. [Dryad's WUMI2 release](https://doi.org/10.5061/dryad.sf7m0cg72) contains 21,693 events. Use the linked 18,646-record file to preserve the locations in the original figure.

### Map layers

The local release candidate `maxent-map-data.zip` contains 24 data files, a manifest and source notes. Its size is 66,726,069 bytes and its SHA-256 is `4fd4863e150ae2f62cc2e30e5316478a850977aa1e0ef34b2110eeb7e42b6eed`. Extract it into `data/local/` to create `data/local/maps/`. It contains no wildfire observations.

The Zenodo deposit is pending. To assemble the same map inputs directly, use these sources and locations. The [manifest](manifest.csv) gives the individual filenames and SHA-256 checksums.

1. The introductory map uses the [US EPA Level III ecoregions](https://www.epa.gov/eco-research/level-iii-and-iv-ecoregions-continental-united-states) with and without state boundaries. Download the seven files in each of the pinned [us_eco_l3](https://github.com/jtbuch/smlfire1.0/tree/a3f2e30ca5928aabdcdda1d30900aefd33a6cf57/data/us_eco_l3) and [us_eco_l3_state_boundaries](https://github.com/jtbuch/smlfire1.0/tree/a3f2e30ca5928aabdcdda1d30900aefd33a6cf57/data/us_eco_l3_state_boundaries) directories. Keep both directory names under `data/local/maps/`. Both layers have `US_L3CODE`. The state layer also has `STATE_NAME`. The original EPA metadata dated April 16, 2013 accompanies each layer. The optional Level IV branch is unused by the paper figures.
2. Download Natural Earth's [land layer](https://naturalearth.s3.amazonaws.com/50m_physical/ne_50m_land.zip) (4.1.0) and [state boundaries](https://naturalearth.s3.amazonaws.com/50m_cultural/ne_50m_admin_1_states_provinces_lakes.zip) (5.1.1) at 1:50 million. Under `data/local/maps/shapefiles/natural_earth/`, extract the land files into `physical/` and the state files into `cultural/`. Keep the `.shp`, `.shx`, `.dbf`, `.prj` and `.cpg` files together. The script directs Cartopy to these [public domain layers](https://www.naturalearthdata.com/about/terms-of-use/).

## Saved MATLAB inputs

Each fit run contains one directory for each model. The four elastic net directories are `elastic_net_alpha_095`, `elastic_net_alpha_040`, `elastic_net_alpha_015` and `elastic_net_alpha_005`. The other two are `group_lasso` and `infinity_norm`. Each directory contains the following files.

| File | Variable | Contents |
| --- | --- | --- |
| `regularization_path.mat` | `lambda` | Regularization parameters |
| `probabilities.mat` | `reshaped_sol_p` | Monthly probabilities with missing cells restored |
| `coefficients.mat` | `sol_w` | Coefficients by feature and path column |
| `group_entries.mat` | `ind_threshold_groups` | First active MATLAB column per group, or zero if the group never enters |
| `run_info.mat` | `info` | Normalized grid, solver settings, iteration counts, stopping reasons and timings |

The [figure script](../results/figures/generate_figures.py) writes 24 monthly NetCDF files under `results/generated/figures/netcdf/` and eight figure files in its parent directory. To select a run in the notebook, pass its directory to `select_fits` in cell 3. Run through the regularization path plot for Figures 1–4.

The [feature index](../results/tables/features.csv) records the 35 MATLAB row indices and groups from the [loader](../src/data_processing/prepare_wildfire_data.m) in Table 2 display order. The names come from the retained columns of the two climate HDF5 blocks. The [table script](../results/tables/generate_tables.py) uses NumPy and SciPy to read the saved paths. It selects features by testing the last coefficient column for nonzero entries.

## Planned Zenodo release

We plan to deposit the map archive and the six verified 141-point fits in a versioned Zenodo record. The results archive will identify each model, solver and grid and include the MAT files above, iteration counts, stopping reasons, checksums and the Git commit used to generate them. The release README will cite the version DOI, and the record will link back to that commit. Generate intermediate NetCDF maps locally. The WUMI fire list remains a separate download.
