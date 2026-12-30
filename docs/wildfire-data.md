# Monthly wildfire data for the western United States, 1984–2020

The [unscaled SMLFire file](https://zenodo.org/records/7277980/files/clim_fire_freq_12km_w2020_data.h5?download=1) contains monthly fire counts, predictors and region codes for a 12 km grid. You can recover the [35 predictors](#select-the-35-predictors) and [regional assignments](#read-the-region-codes) used in the paper from this file without running MaxEnt. The [MaxEnt preprocessing](#maxent-preprocessing) described at the end of this guide combines the 444 months into 12 calendar months.

## Download the data

Download `clim_fire_freq_12km_w2020_data.h5` (3.7 GB) from [SMLFire1.0 on Zenodo](https://zenodo.org/records/7277980). From the repository root, run

```sh
mkdir -p data/local
curl -fL -o data/local/clim_fire_freq_12km_w2020_data.h5 \
  'https://zenodo.org/records/7277980/files/clim_fire_freq_12km_w2020_data.h5?download=1'
```

The [manifest](../data/manifest.csv) lists file sizes and SHA-256 checksums. The fire list and map layers below are optional for reading the monthly data. To verify the included [fire list](../data/west_US_fires_1984_2020.txt) and download the map layers, run `python src/postprocessing/download_plot_data.py` from the repository root. The [script](../src/postprocessing/download_plot_data.py) saves the map layers in `data/local/maps/`. For a manual download, keep the four files for each EPA layer together.

| Download | Use |
| --- | --- |
| [WUMI fire list](https://raw.githubusercontent.com/jtbuch/smlfire1.0/a3f2e30ca5928aabdcdda1d30900aefd33a6cf57/data/west_US_fires_1984_2020.txt) | Date, location and burned area for individual fires |
| EPA Level III boundaries by state ([.shp](https://raw.githubusercontent.com/jtbuch/smlfire1.0/a3f2e30ca5928aabdcdda1d30900aefd33a6cf57/data/us_eco_l3_state_boundaries/us_eco_l3_state_boundaries.shp) · [.shx](https://raw.githubusercontent.com/jtbuch/smlfire1.0/a3f2e30ca5928aabdcdda1d30900aefd33a6cf57/data/us_eco_l3_state_boundaries/us_eco_l3_state_boundaries.shx) · [.dbf](https://raw.githubusercontent.com/jtbuch/smlfire1.0/a3f2e30ca5928aabdcdda1d30900aefd33a6cf57/data/us_eco_l3_state_boundaries/us_eco_l3_state_boundaries.dbf) · [.prj](https://raw.githubusercontent.com/jtbuch/smlfire1.0/a3f2e30ca5928aabdcdda1d30900aefd33a6cf57/data/us_eco_l3_state_boundaries/us_eco_l3_state_boundaries.prj)) | Apply SMLFire’s state restrictions |
| EPA Level III boundaries without state divisions ([.shp](https://raw.githubusercontent.com/jtbuch/smlfire1.0/a3f2e30ca5928aabdcdda1d30900aefd33a6cf57/data/us_eco_l3/us_eco_l3.shp) · [.shx](https://raw.githubusercontent.com/jtbuch/smlfire1.0/a3f2e30ca5928aabdcdda1d30900aefd33a6cf57/data/us_eco_l3/us_eco_l3.shx) · [.dbf](https://raw.githubusercontent.com/jtbuch/smlfire1.0/a3f2e30ca5928aabdcdda1d30900aefd33a6cf57/data/us_eco_l3/us_eco_l3.dbf) · [.prj](https://raw.githubusercontent.com/jtbuch/smlfire1.0/a3f2e30ca5928aabdcdda1d30900aefd33a6cf57/data/us_eco_l3/us_eco_l3.prj)) | Draw ecoregion outlines across state lines |
| Natural Earth [land](https://naturalearth.s3.amazonaws.com/50m_physical/ne_50m_land.zip) and [states and provinces](https://naturalearth.s3.amazonaws.com/50m_cultural/ne_50m_admin_1_states_provinces_lakes.zip) | Draw the base map |

## Read the data in MATLAB

From the repository root, use the [standalone example](../examples/read_wildfire_months.m) to read January 1984. If the file is elsewhere, set `file` to its path.

```matlab
addpath('examples')
file = fullfile('data','local','clim_fire_freq_12km_w2020_data.h5');
months = read_wildfire_months(file,0);
january = months{1};
studyCells = january(~isnan(january.Tmax),:);
disp(studyCells(1:5,{'date','X','Y','reg_indx','unmatched','fire_freq','Tmax'}))
```

The table `january` contains all 32,240 grid cells. The table `studyCells` retains 23,903 cells, including those with region code 0. The first 35 variables are the unscaled predictors. The remaining variables give the five fields of block 2, the first day of the month (`date`) and a logical indicator for region code 0 (`unmatched`).

To read all 444 months, run `months = read_wildfire_months(file);`. The result is a cell array of tables. For example, `months{444}` contains December 2020. To limit memory use, pass a vector of zero-based month indices such as `0:11` for 1984. The function returns the tables in the requested order.

## Fire records and monthly counts

The [Western US MTBS-Interagency (WUMI) data](https://doi.org/10.5061/dryad.sf7m0cg72) describe individual fires. The fire list linked above contains 18,646 records from 1984 through 2020 for the continental United States west of 103° W. The `final_year`, `final_month`, `final_day`, `final_lon`, `final_lat` and `final_area_ha` fields give each fire’s date, location and burned area in hectares.

WUMI combines state and federal agency records of fires covering at least 1 km² with records from the Monitoring Trends in Burn Severity (MTBS) program for fires covering at least 4 km². [Buch et al., Section 2](https://gmd.copernicus.org/articles/16/3407/2023/) describe the selection criteria and report reduced coverage of fires of 4 km² or less in 2018–2020, especially in nonforested areas outside California.

[SMLFire](https://github.com/jtbuch/smlfire1.0/blob/a3f2e30ca5928aabdcdda1d30900aefd33a6cf57/scripts/fire_utils.py#L1120-L1149) assigns each fire to a grid cell and a month. Each row of the monthly file describes a 12 km × 12 km cell in one month. If two fires occur in the same cell during that month, the row records `fire_freq = 2`. If no fire was recorded, the row has `fire_freq = 0`.

## Read the monthly HDF5 file

The three values arrays under `/df` share the same 14,314,560 rows in the same order. Each month occupies 32,240 consecutive rows. Within a month, `X` runs from 0 through 154 for each value of `Y` from 0 through 207.

| Values | Column names | Columns | Storage type |
| --- | --- | ---: | --- |
| `/df/block0_values` | `/df/block0_items` | 38 predictors | 32-bit floating point |
| `/df/block1_values` | `/df/block1_items` | 8 predictors | 64-bit floating point |
| `/df/block2_values` | `/df/block2_items` | 5 fields | 64-bit integer |

In MATLAB, `h5read` returns these arrays with fields along the first dimension. Transpose each array to put observations in rows. Convert both predictor blocks to double precision before joining them.

Use the same row numbers in block 2 as in the predictor blocks to keep fire counts, dates and region codes aligned.

| Column | Field | Meaning |
| ---: | --- | --- |
| 1 | `fire_freq` | Number of recorded fires |
| 2 | `month` | Months since January 1984, from 0 to 443 |
| 3 | `reg_indx` | SMLFire region code, from 0 to 18 |
| 4 | `X` | Grid column index, from 0 to 154 |
| 5 | `Y` | Grid row index, from 0 to 207 |

For month index `m`, the year is `1984 + floor(m/12)` and the calendar month is `1 + mod(m,12)`. Thus indices 0, 11, 12 and 443 correspond to January 1984, December 1984, January 1985 and December 2020. The pair `(X,Y)` identifies the same grid cell in every month. The [SMLFire grid](https://github.com/jtbuch/smlfire1.0/blob/a3f2e30ca5928aabdcdda1d30900aefd33a6cf57/data/burnarea_12km.nc) provides the projected coordinates in meters. The HDF5 file stores the zero-based indices into those coordinate vectors.

Missing predictor values appear as `NaN`. To recover the study cells, keep rows where `Tmax` (block 0, column 1) is present. This selects the same 23,903 cells in every month. All 35 selected predictors have values in those rows. Keep rows with zero fires and rows with [region code 0](#read-the-region-codes).

## Select the 35 predictors

Read the columns below in order of the `index` field in [features.csv](../data/features.csv). The CSV groups predictors by subject, so sort it numerically by `index` before comparing names. The block numbers follow the file. Column numbers and positions in `/df/axis0` start at 1.

For example, `Antprec_lag1` is the first column of block 1. It occupies position 4 in the original data frame (`/df/axis0`) and position 28 among the selected predictors. To recover the same order from the full blocks, concatenate block 0 followed by block 1 and remove columns 4, 6, 7, 9, 11, 12, 13, 14, 30, 35 and 38 in one operation.

| Index | Field | Block | Column | `axis0` | Description | Source |
| ---: | --- | ---: | ---: | ---: | --- | --- |
| 1 | `Tmax` | 0 | 1 | 1 | Mean of daily high temperatures | [nClimGrid][clim] |
| 2 | `VPD` | 0 | 2 | 2 | Mean vapor pressure deficit (VPD) | [nClimGrid][clim] and [PRISM][prism] |
| 3 | `Prec` | 0 | 3 | 3 | Monthly precipitation total | [nClimGrid][clim] |
| 4 | `Wind` | 0 | 5 | 7 | Wind speed | [UCLA ERA5-WRF][wrf] |
| 5 | `FM1000` | 0 | 8 | 11 | Monthly mean moisture content of 1,000-hour dead fuels | [gridMET][gridmet] |
| 6 | `AvgVPD_3mo` | 0 | 10 | 13 | Mean VPD over the preceding 3 months | [nClimGrid][clim] and [PRISM][prism] |
| 7 | `FFWI_max7` | 0 | 15 | 19 | Monthly maximum of the 7-day running mean of the Fosberg Fire Weather Index | [UCLA ERA5-WRF][wrf] |
| 8 | `Tmin` | 0 | 16 | 20 | Mean of daily low temperatures | [nClimGrid][clim] |
| 9 | `Camp_dist` | 0 | 17 | 21 | Mean distance to the nearest campground, static | [USCampgrounds][camp] |
| 10 | `Camp_num` | 0 | 18 | 22 | Mean campground count, static | [USCampgrounds][camp] |
| 11 | `Road_dist` | 0 | 19 | 23 | Mean distance to the nearest highway, static | [Natural Earth][roads] |
| 12 | `Avgprec_4mo` | 0 | 20 | 25 | Mean monthly precipitation total over the preceding 4 months | [nClimGrid][clim] |
| 13 | `Avgprec_2mo` | 0 | 21 | 26 | Mean monthly precipitation total over the preceding 2 months | [nClimGrid][clim] |
| 14 | `VPD_max3` | 0 | 22 | 27 | Monthly maximum of the 3-day running mean of VPD | [UCLA ERA5-WRF][wrf] |
| 15 | `VPD_max7` | 0 | 23 | 28 | Monthly maximum of the 7-day running mean of VPD | [UCLA ERA5-WRF][wrf] |
| 16 | `Tmax_max3` | 0 | 24 | 29 | Monthly maximum of the 3-day running mean of daily highs | [UCLA ERA5-WRF][wrf] |
| 17 | `Tmax_max7` | 0 | 25 | 30 | Monthly maximum of the 7-day running mean of daily highs | [UCLA ERA5-WRF][wrf] |
| 18 | `Tmin_max3` | 0 | 26 | 31 | Monthly maximum of the 3-day running mean of daily lows | [UCLA ERA5-WRF][wrf] |
| 19 | `Tmin_max7` | 0 | 27 | 32 | Monthly maximum of the 7-day running mean of daily lows | [UCLA ERA5-WRF][wrf] |
| 20 | `Slope` | 0 | 28 | 33 | Mean terrain slope, static | USGS |
| 21 | `Southness` | 0 | 29 | 34 | Mean southward exposure of the terrain, static | USGS |
| 22 | `AvgVPD_2mo` | 0 | 31 | 36 | Mean VPD over the preceding 2 months | [nClimGrid][clim] and [PRISM][prism] |
| 23 | `SWE_mean` | 0 | 32 | 37 | Monthly mean of daily snow water equivalent (SWE) | [NSIDC][snow] |
| 24 | `SWE_max` | 0 | 33 | 38 | Monthly maximum of daily SWE | [NSIDC][snow] |
| 25 | `AvgSWE_3mo` | 0 | 34 | 39 | Mean of monthly mean SWE over the preceding 3 months | [NSIDC][snow] |
| 26 | `Biomass` | 0 | 36 | 41 | Aboveground biomass from the 2010 map, static | [Spawn et al.][bio] |
| 27 | `Lightning` | 0 | 37 | 44 | Monthly lightning strike density | [NLDN][nldn] |
| 28 | `Antprec_lag1` | 1 | 1 | 4 | Mean of the 12 monthly precipitation totals in the previous calendar year | [nClimGrid][clim] |
| 29 | `Forest` | 1 | 2 | 5 | Annual share of the cell covered by forest | [NLCD][nlcd] |
| 30 | `Grassland` | 1 | 3 | 9 | Annual share of the cell covered by grassland | [NLCD][nlcd] |
| 31 | `Urban` | 1 | 4 | 17 | Annual share of the cell in the four developed land classes combined | [NLCD][nlcd] |
| 32 | `Antprec_lag2` | 1 | 5 | 24 | Mean of the 12 monthly precipitation totals two calendar years earlier | [nClimGrid][clim] |
| 33 | `Popdensity` | 1 | 6 | 42 | Annual population variable | [SILVIS][silvis] |
| 34 | `Housedensity` | 1 | 7 | 43 | Annual mean housing density | [SILVIS][silvis] |
| 35 | `Shrub` | 1 | 8 | 46 | Annual share of the cell covered by shrubland | [NLCD][nlcd] |

[Buch et al., Section 2.3](https://gmd.copernicus.org/articles/16/3407/2023/) describe how the source data were aggregated to the grid. Averages over preceding months exclude the current month. SMLFire repeats each annual value across the months of that year and uses the same static values throughout the record. The [preparation code](https://github.com/jtbuch/smlfire1.0/blob/a3f2e30ca5928aabdcdda1d30900aefd33a6cf57/scripts/fire_utils.py#L1016-L1058) specifies the fields and time periods for each predictor.

## Read the region codes

Use `reg_indx` directly for each grid cell. The code stays fixed across all 444 months. [SMLFire’s 18 named regions](https://github.com/jtbuch/smlfire1.0/blob/a3f2e30ca5928aabdcdda1d30900aefd33a6cf57/scripts/fire_utils.py#L261-L275) combine one or more EPA Level III ecoregions. The [selection rules](https://github.com/jtbuch/smlfire1.0/blob/a3f2e30ca5928aabdcdda1d30900aefd33a6cf57/scripts/fire_utils.py#L146-L221) use the EPA layer with state boundaries. They match `US_L3CODE` and, where listed, `STATE_NAME`. For example, points in the Cascades (EPA code 4) receive SMLFire code 1 in California and code 5 in Oregon and Washington.

Code 0 means that the point matches none of the 18 selections. The state filter applies to every EPA code in the row. “None” means that SMLFire imposes no state restriction. The last column counts cells with a value for `Tmax` in a single month.

| Code | SMLFire identifier | Display name | State filter | EPA Level III codes and names | Retained cells |
| ---: | --- | --- | --- | --- | ---: |
| 0 | — | Unmatched | — | No match under the rules below | 1,541 |
| 1 | `ca_sierra` | Sierra Nevada | California | 4 Cascades · 5 Sierra Nevada · 9 Eastern Cascades Slopes and Foothills | 585 |
| 2 | `ca_north_coast` | North Coast | California | 1 Coast Range · 78 Klamath Mountains/California High North Coast Range | 320 |
| 3 | `ca_cent_coast` | Central Coast | California | 6 Central California Foothills and Coastal Mountains | 523 |
| 4 | `ca_south_coast` | South Coast | California | 8 Southern California Mountains · 85 Southern California/Northern Baja Coast | 250 |
| 5 | `pnw_mts` | Pacific NW Mts. | Washington, Oregon | 1 Coast Range · 4 Cascades · 9 Eastern Cascades Slopes and Foothills · 77 North Cascades · 78 Klamath Mountains/California High North Coast Range | 1,155 |
| 6 | `columbia_plateau` | Columbia Plateau | None | 10 Columbia Plateau | 578 |
| 7 | `northern_rockies` | Northern Rockies | None | 15 Northern Rockies · 41 Canadian Rockies | 699 |
| 8 | `middle_rockies` | Middle Rockies | None | 11 Blue Mountains · 16 Idaho Batholith · 17 Middle Rockies | 2,050 |
| 9 | `southern_rockies` | Southern Rockies | None | 19 Wasatch and Uinta Mountains · 21 Southern Rockies | 1,335 |
| 10 | `am_semidesert` | AM Semidesert | None | 14 Mojave Basin and Range · 81 Sonoran Basin and Range | 1,703 |
| 11 | `aznm_mts` | AZ/NM Mts. | None | 23 Arizona/New Mexico Mountains · 79 Madrean Archipelago | 1,042 |
| 12 | `im_semidesert` | IM Semidesert | None | 12 Snake River Plain · 18 Wyoming Basin · 80 Northern Basin and Range | 2,261 |
| 13 | `im_desert` | IM Desert | None | 13 Central Basin and Range | 2,158 |
| 14 | `northern_great_plains` | Northern Great Plains | Montana, Wyoming | 42 Northwestern Glaciated Plains · 43 Northwestern Great Plains | 2,070 |
| 15 | `high_plains` | High Plains | None | 25 High Plains | 1,617 |
| 16 | `colorado_plateau` | CO Plateau | None | 20 Colorado Plateaus · 22 Arizona/New Mexico Plateau | 1,969 |
| 17 | `sw_tablelands` | SW Tablelands | None | 26 Southwestern Tablelands | 914 |
| 18 | `ch_desert` | CH Desert | None | 24 Chihuahuan Deserts | 1,133 |

## MaxEnt preprocessing

The [MATLAB loader](../src/data_processing/prepare_wildfire_data.m) prepares the monthly data for fitting. To work with the original time series, keep the 444 months and the unscaled values described above.

1. For each retained cell, average each predictor over the 37 Januaries, then over the 37 Februaries, and so on. The resulting matrix has 286,836 rows (23,903 cells × 12 calendar months) and 35 columns.
2. Scale each column to the interval [0, 1]. Subtract the column minimum from each entry and divide by the original column range.
3. For each cell and calendar month, sum `fire_freq` across the 37 years. Mark the pair as positive if the sum is at least one. The data contain 13,477 positive pairs.
4. For each region code, including 0, count all retained pairs with that code. Give each positive pair the reciprocal of this count and each other pair zero. Normalize the weights across all codes to sum to one. The weighted column means give the empirical feature means.

The [prior](../data/pred_fire_masked_prob_all_mons.h5) comes from two random forests, one for May through September and one for October through April. [Section 5.2 of the paper](https://www.mdpi.com/1099-4300/26/8/691) describes their training on fire presence and absence. The loader reads the monthly probabilities, checks that the missing values match the predictor mask, and replaces each zero with one tenth of the smallest nonzero probability. It then normalizes the prior over all retained pairs.

[clim]: https://www.ncei.noaa.gov/metadata/geoportal/rest/metadata/item/gov.noaa.ncdc%3AC00332/html
[prism]: https://data.prism.oregonstate.edu/PRISM_datasets.pdf#page=2
[wrf]: https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2021JD035699
[gridmet]: https://developers.google.com/earth-engine/datasets/catalog/IDAHO_EPSCOR_GRIDMET
[camp]: https://uscampgrounds.info/takeit.html
[roads]: https://www.naturalearthdata.com/downloads/10m-cultural-vectors/roads/
[snow]: https://nsidc.org/sites/default/files/documents/user-guide/nsidc-0719-v001-userguide.pdf
[bio]: https://daac.ornl.gov/cgi-bin/dsviewer.pl?ds_id=1763.2021
[nldn]: https://www.vaisala.com/en/products/national-lightning-detection-network-nldn
[nlcd]: https://www.mrlc.gov/data/statistics/national-land-cover-database-2019-nlcd2019-statistics-2019
[silvis]: https://silvis.forest.wisc.edu/data/wui-change/
