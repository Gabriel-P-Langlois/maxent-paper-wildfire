"""Render Figures 1–4 from the saved wildfire fits.

Plotting code adapted from Jatan Buch's wildfire notebook.
"""
import argparse
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import geopandas as gpd
import matplotlib.colors as colors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.io as sio
import xarray
from cartopy import config as cartopy_config
from pyproj import Transformer
from tqdm import tqdm

from plot_settings import params

root = Path(__file__).resolve().parents[2]
results = root / 'results'
data_dir = root / 'data'
map_dir = data_dir / 'local' / 'maps'
cartopy_config['pre_existing_data_dir'] = map_dir
plt.rcParams.update(params)
plot_dir = results / 'figures'
nc_dir = plot_dir / 'netcdf'
alpha_vals = [0.95, 0.40, 0.15, 0.05]
llmax_arr = np.array([0.95, 0.40, 0.15, 0.05])


def select_fits(folder=None):
    if folder is None:
        runs = [p for p in (results / 'fits').glob('*') if p.is_dir()]
        if len(runs) != 1:
            raise ValueError('Specify the fit directory when there is no unique run.')
        folder = runs[0]
    folder = Path(folder).resolve()
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    nc_dir.mkdir(parents=True, exist_ok=True)
    return folder


def model_name(alpha):
    return 'elastic_net_alpha_' + f'{alpha:.2f}'.replace('.', '')


def map_file(model, value, entry=False):
    suffix = f'entry_{value}' if entry else 't_' + f'{value:.3f}'.replace('.', '')
    return nc_dir / f'{model}_{suffix}.nc'


def path_entries(fit_dir, model):
    folder = fit_dir / model
    entries = sio.loadmat(folder / 'group_entries.mat')['ind_threshold_groups']
    grid = sio.loadmat(folder / 'regularization_path.mat')['lambda'][0]
    # MATLAB starts at one. A zero denotes a group that never entered.
    return entries.ravel().astype(int) - 1, grid


def save_maps(fit_dir, prior_xarr, model, values=None):
    folder = fit_dir / model
    grid = sio.loadmat(folder / 'regularization_path.mat')['lambda'][0]
    grid = np.round(grid / grid.max(), 3)
    if values is None:
        entries, _ = path_entries(fit_dir, model)
        indices = entries[entries >= 0]
    else:
        matched, indices, _ = np.intersect1d(grid, values, return_indices=True)
        if len(matched) != len(np.unique(values)):
            raise ValueError(f'Missing path values for {model}')
    probabilities = sio.loadmat(folder / 'probabilities.mat')['reshaped_sol_p']
    for i in indices:
        monthly = prior_xarr.copy(data=probabilities[:, i].reshape(prior_xarr.shape))
        dest = map_file(model, i, entry=True) if values is None else map_file(model, grid[i])
        monthly.to_netcdf(dest)


def paper_maps(fit_dir, prior_xarr):
    for model in [*map(model_name, alpha_vals), 'group_lasso', 'infinity_norm']:
        save_maps(fit_dir, prior_xarr, model, llmax_arr)


def coord_transform(coord_a, coord_b, input_crs= 'WGS84', output_crs= 'EPSG:5070'):
    #function to convert coordinates between different reference systems with a little help from pyproj.Transformer
    #custom crs i/o with https://gis.stackexchange.com/questions/427786/pyproj-and-a-custom-crs

    transformer= Transformer.from_crs(input_crs, output_crs, always_xy= True)

    # we add another if-else loop to account for differences in input size: for different sizes, we first construct a meshgrid,
    # before transforming coordinates. Thus, the output types will differ depending on the input.
    if len(coord_a) == len(coord_b):
        return transformer.transform(coord_a, coord_b)
    else:
        coord_grid_a, coord_grid_b= np.meshgrid(coord_a, coord_b)
        return transformer.transform(coord_grid_a, coord_grid_b)


def load_inputs():
    wildfire_df= pd.read_csv(data_dir / 'west_US_fires_1984_2020.txt',
                             usecols= (0, 1, 9, 18, 19, 20, 21, 22, 23, 24), delimiter= ',')
    prior_df= pd.read_hdf(data_dir / 'pred_fire_masked_prob_all_mons.h5')
    prior_xarr= xarray.DataArray(data= prior_df[0].to_numpy().reshape(208, 155),
                        dims=["Y", "X"],
                        coords=dict(
                            X=(["X"], np.linspace(-2349250, -501250, 155)),
                            Y=(["Y"], np.linspace(3166500, 682500, 208)),),)
    for i in tqdm(range(11)):
        tmp_prior_xarr= xarray.DataArray(data= prior_df[i+1].to_numpy().reshape(208, 155),
                        dims=["Y", "X"],
                        coords=dict(
                            X=(["X"], np.linspace(-2349250, -501250, 155)),
                            Y=(["Y"], np.linspace(3166500, 682500, 208)),),)
        prior_xarr= xarray.concat([prior_xarr, tmp_prior_xarr], dim= 'month')
    lat_long_fire_grid= coord_transform(prior_xarr['X'][:].data, prior_xarr['Y'][:].data, input_crs= 'EPSG:5070', output_crs= 'EPSG:4326')
    return wildfire_df, prior_xarr, lat_long_fire_grid


def bailey_ecoprovince_shp(region, lflag = 'L3', sbflag= True, coord= False):

    #reading in the shape file publcily available on the EPA website here: https://www.epa.gov/eco-research/level-iii-and-iv-ecoregions-continental-united-states
    #sbflag = False for plotting without state boundaries
    if lflag == 'L3':
        if not sbflag:
            ecoregionshp= gpd.read_file(map_dir / 'us_eco_l3/us_eco_l3.shp')
        else:
            ecoregionshp= gpd.read_file(map_dir / 'us_eco_l3_state_boundaries/us_eco_l3_state_boundaries.shp')
    elif lflag == 'L4':
        ecoregionshp= gpd.read_file(map_dir / 'us_eco_l4_state_boundaries/us_eco_l4.shp')

    if not sbflag:
        if region == "ca_south_coast":
            regshp= ecoregionshp[((ecoregionshp['US_L3CODE'] == '8')|(ecoregionshp['US_L3CODE'] == '85'))]
        elif region == "ca_cent_coast":
            regshp= ecoregionshp[(ecoregionshp['US_L3CODE'] == '6')]
        elif region == "ca_sierra":
            regshp= ecoregionshp[((ecoregionshp['US_L3CODE'] == '4')|(ecoregionshp['US_L3CODE'] == '5')|(ecoregionshp['US_L3CODE'] == '9'))]
        elif region == "ca_north_coast":
            regshp= ecoregionshp[((ecoregionshp['US_L3CODE'] == '1')|(ecoregionshp['US_L3CODE'] == '78'))];
        elif region == "pnw_mts":
            regshp= ecoregionshp[((ecoregionshp['US_L3CODE'] == '1')| \
                (ecoregionshp['US_L3CODE'] == '4')|(ecoregionshp['US_L3CODE'] == '9')|(ecoregionshp['US_L3CODE'] == '77')|(ecoregionshp['US_L3CODE'] == '78'))]
        elif region == "northern_great_plains":
            regshp= ecoregionshp[((ecoregionshp['US_L3CODE'] == '42')|(ecoregionshp['US_L3CODE'] == '43'))]
    else:
        if region == "ca_south_coast":
            regshp= ecoregionshp[(ecoregionshp['STATE_NAME'] == 'California')&
                     ((ecoregionshp['US_L3CODE'] == '8')|(ecoregionshp['US_L3CODE'] == '85'))]
        elif region == "ca_cent_coast":
            regshp= ecoregionshp[(ecoregionshp['STATE_NAME'] == 'California')&(ecoregionshp['US_L3CODE'] == '6')]
        elif region == "ca_sierra":
            regshp= ecoregionshp[(ecoregionshp['STATE_NAME'] == 'California')&
                     ((ecoregionshp['US_L3CODE'] == '4')|(ecoregionshp['US_L3CODE'] == '5')|(ecoregionshp['US_L3CODE'] == '9'))]
        elif region == "ca_north_coast":
            regshp= ecoregionshp[(ecoregionshp['STATE_NAME'] == 'California')&
                     ((ecoregionshp['US_L3CODE'] == '1')|(ecoregionshp['US_L3CODE'] == '78'))]
        elif region == "ca_total":
            regshp= ecoregionshp[(ecoregionshp['STATE_NAME'] == 'California')&
                     ((ecoregionshp['US_L3CODE'] == '1')|(ecoregionshp['US_L3CODE'] == '4')|(ecoregionshp['US_L3CODE'] == '5')\
                      |(ecoregionshp['US_L3CODE'] == '6')|(ecoregionshp['US_L3CODE'] == '8')|(ecoregionshp['US_L3CODE'] == '9')\
                      |(ecoregionshp['US_L3CODE'] == '78')|(ecoregionshp['US_L3CODE'] == '85'))];
        elif region == "pnw_mts":
            regshp= ecoregionshp[((ecoregionshp['STATE_NAME'] == 'Washington')|(ecoregionshp['STATE_NAME'] == 'Oregon'))&((ecoregionshp['US_L3CODE'] == '1')| \
                (ecoregionshp['US_L3CODE'] == '4')|(ecoregionshp['US_L3CODE'] == '9')|(ecoregionshp['US_L3CODE'] == '77')|(ecoregionshp['US_L3CODE'] == '78'))]
        elif region == "northern_great_plains":
            regshp= ecoregionshp[((ecoregionshp['STATE_NAME'] == 'Montana')|(ecoregionshp['STATE_NAME'] == 'Wyoming'))&\
                             ((ecoregionshp['US_L3CODE'] == '42')|(ecoregionshp['US_L3CODE'] == '43'))]

    if region == "columbia_plateau":
        regshp= ecoregionshp[(ecoregionshp['US_L3CODE'] == '10')]
    elif region == "northern_rockies":
        regshp= ecoregionshp[(ecoregionshp['US_L3CODE'] == '15')|(ecoregionshp['US_L3CODE'] == '41')]
    elif region == "middle_rockies":
        regshp= ecoregionshp[(ecoregionshp['US_L3CODE'] == '11')|(ecoregionshp['US_L3CODE'] == '16')|(ecoregionshp['US_L3CODE'] == '17')]
    elif region == "southern_rockies":
        regshp= ecoregionshp[(ecoregionshp['US_L3CODE'] == '19')|(ecoregionshp['US_L3CODE'] == '21')]
    elif region == "colorado_plateau":
        regshp= ecoregionshp[(ecoregionshp['US_L3CODE'] == '20')|(ecoregionshp['US_L3CODE'] == '22')]
    elif region == "am_semidesert":
        regshp= ecoregionshp[(ecoregionshp['US_L3CODE'] == '14')|(ecoregionshp['US_L3CODE'] == '81')]
    elif region == "aznm_mts":
        regshp= ecoregionshp[(ecoregionshp['US_L3CODE'] == '23')|(ecoregionshp['US_L3CODE'] == '79')]
    elif region == "im_semidesert":
        regshp= ecoregionshp[(ecoregionshp['US_L3CODE'] == '12')|(ecoregionshp['US_L3CODE'] == '18')|(ecoregionshp['US_L3CODE'] == '80')]
    elif region == "im_desert":
        regshp= ecoregionshp[(ecoregionshp['US_L3CODE'] == '13')]
    elif region == "ch_desert":
        regshp= ecoregionshp[(ecoregionshp['US_L3CODE'] == '24')]
    elif region == "high_plains":
        regshp= ecoregionshp[(ecoregionshp['US_L3CODE'] == '25')]
    elif region == "sw_tablelands":
        regshp= ecoregionshp[(ecoregionshp['US_L3CODE'] == '26')]

    return regshp


def load_regions():
    sierra_gdf= bailey_ecoprovince_shp(region= 'ca_sierra', sbflag= True)
    sierra_gdf= sierra_gdf.to_crs(epsg= 4326)
    scoast_gdf= bailey_ecoprovince_shp(region= 'ca_south_coast', sbflag= False)
    scoast_gdf= scoast_gdf.to_crs(epsg= 4326)
    ncoast_gdf= bailey_ecoprovince_shp(region= 'ca_north_coast', sbflag= True)
    ncoast_gdf= ncoast_gdf.to_crs(epsg= 4326)
    ccoast_gdf= bailey_ecoprovince_shp(region= 'ca_cent_coast', sbflag= False)
    ccoast_gdf= ccoast_gdf.to_crs(epsg= 4326)

    pnw_gdf= bailey_ecoprovince_shp(region= 'pnw_mts', sbflag= True)
    pnw_gdf= pnw_gdf.to_crs(epsg= 4326)
    columbia_plateau_gdf= bailey_ecoprovince_shp(region= 'columbia_plateau', sbflag= False)
    columbia_plateau_gdf= columbia_plateau_gdf.to_crs(epsg= 4326)

    nrockies_gdf= bailey_ecoprovince_shp(region= 'northern_rockies', sbflag= False)
    nrockies_gdf= nrockies_gdf.to_crs(epsg= 4326)
    mrockies_gdf= bailey_ecoprovince_shp(region= 'middle_rockies', sbflag= False)
    mrockies_gdf= mrockies_gdf.to_crs(epsg= 4326)
    srockies_gdf= bailey_ecoprovince_shp(region= 'southern_rockies', sbflag= False)
    srockies_gdf= srockies_gdf.to_crs(epsg= 4326)

    col_plat_gdf= bailey_ecoprovince_shp(region= 'colorado_plateau', sbflag= False)
    col_plat_gdf= col_plat_gdf.to_crs(epsg= 4326)
    am_semidesert_gdf= bailey_ecoprovince_shp(region= 'am_semidesert', sbflag= False)
    am_semidesert_gdf= am_semidesert_gdf.to_crs(epsg= 4326)
    aznm_mts_gdf=  bailey_ecoprovince_shp(region= 'aznm_mts', sbflag= False)
    aznm_mts_gdf= aznm_mts_gdf.to_crs(epsg= 4326)

    im_semidesert_gdf= bailey_ecoprovince_shp(region= 'im_semidesert', sbflag= False)
    im_semidesert_gdf= im_semidesert_gdf.to_crs(epsg= 4326)
    im_desert_gdf= bailey_ecoprovince_shp(region= 'im_desert', sbflag= False)
    im_desert_gdf= im_desert_gdf.to_crs(epsg= 4326)
    ch_desert_gdf= bailey_ecoprovince_shp(region= 'ch_desert', sbflag= False)
    ch_desert_gdf= ch_desert_gdf.to_crs(epsg= 4326)

    ngreat_plains_gdf= bailey_ecoprovince_shp(region= 'northern_great_plains', sbflag= True)
    ngreat_plains_gdf= ngreat_plains_gdf.to_crs(epsg= 4326)
    high_plains_gdf= bailey_ecoprovince_shp(region= 'high_plains', sbflag= False)
    high_plains_gdf= high_plains_gdf.to_crs(epsg= 4326)
    sw_table_gdf= bailey_ecoprovince_shp(region= 'sw_tablelands', sbflag= False)
    sw_table_gdf= sw_table_gdf.to_crs(epsg= 4326)

    forest_area_gdf= pd.concat([sierra_gdf, ncoast_gdf, ccoast_gdf, scoast_gdf, pnw_gdf, nrockies_gdf, mrockies_gdf, srockies_gdf, aznm_mts_gdf], axis= 0)
    desert_area_gdf= pd.concat([columbia_plateau_gdf, col_plat_gdf, im_semidesert_gdf, im_desert_gdf, am_semidesert_gdf, ch_desert_gdf, sw_table_gdf], axis= 0)
    plains_area_gdf= pd.concat([ngreat_plains_gdf, high_plains_gdf], axis= 0)
    return forest_area_gdf, desert_area_gdf, plains_area_gdf


def plot_prior(wildfire_df, prior_xarr, lat_long_fire_grid, regions):
    forest_area_gdf, desert_area_gdf, plains_area_gdf = regions
    extent = [-125, -102, 31, 49]
    central_lon = np.mean(extent[:2])
    central_lat = np.mean(extent[2:])
    #colors= np.random.rand(14)

    fig= plt.figure(figsize=(18, 10))
    gs = fig.add_gridspec(2, 4)

    ax= fig.add_subplot(gs[0:3, 0:2], projection=ccrs.PlateCarree())
    ax.set_extent(extent)
    ax.add_geometries(forest_area_gdf.geometry, crs= ccrs.PlateCarree(), facecolor= colors.to_rgba('forestgreen', alpha= 0.5), \
                                                                              edgecolor= colors.to_rgba('black', alpha= 1.0), lw= 2, zorder= 1)
    ax.add_geometries(desert_area_gdf.geometry, crs= ccrs.PlateCarree(), facecolor= colors.to_rgba('gold', alpha= 0.5), \
                                                                              edgecolor= colors.to_rgba('black', alpha= 1.0), lw= 2, zorder= 1)
    ax.add_geometries(plains_area_gdf.geometry, crs= ccrs.PlateCarree(), facecolor= colors.to_rgba('gray', alpha= 0.5), \
                                                                              edgecolor= colors.to_rgba('black', alpha= 1.0), lw= 2, zorder= 1)
    ax.scatter(wildfire_df['final_lon'], wildfire_df['final_lat'], c= 'black', s= 10, transform=ccrs.PlateCarree())
    ax.tick_params(labeltop=False, top=False, labelright=False, right=True, which='both', labelsize= 30);

    ax.scatter(wildfire_df['final_lon'], wildfire_df['final_lat'], c= 'black', s= 10, transform=ccrs.PlateCarree())

    gl= ax.gridlines(draw_labels=True);
    gl.xlabel_style = {'size': 15, 'color': 'black'}
    gl.ylabel_style = {'size': 18, 'color': 'black'}
    gl.top_labels = False
    gl.right_labels = False
    ax.set_aspect(1.4/1)
    ax.set_title(r'$\rm{Fire \, \, locations} \, (1984-2020)$', fontsize= 22);

    fig.subplots_adjust(wspace= 0.1)

    ax0= fig.add_subplot(gs[0:2, 2:], projection=ccrs.PlateCarree())
    ax0.set_extent(extent);
    ax0.add_feature(cfeature.LAND, edgecolor='black', facecolor= 'white');
    ax0.add_feature(cfeature.STATES, edgecolor='black', zorder= 10);

    gl0= ax0.gridlines(draw_labels=True);
    gl0.xlabel_style = {'size': 15, 'color': 'black'}
    gl0.ylabel_style = {'size': 18, 'color': 'black'}
    gl0.top_labels = False
    gl0.left_labels = False
    gl0.right_labels = False
    ax0.set_aspect(1.4/1)

    norm_prior_xarr= prior_xarr.mean(axis= 0)/((prior_xarr.mean(axis= 0)).sum())
    CS= ax0.pcolormesh(lat_long_fire_grid[0], lat_long_fire_grid[1], np.log10(norm_prior_xarr), vmin= -5.05, vmax= -3.55, cmap=plt.cm.inferno) # normalized fire probability summed over all months
    CS.set_clim(-5.05, -3.55)
    cax= fig.add_axes([ax0.get_position().x1+0.01,ax.get_position().y0+0.03,0.02,ax0.get_position().height - 0.08])
    cbar= fig.colorbar(CS, cax= cax, shrink= 0.7)
    cbar.set_label(r'${\rm log}_{10} \, (p_{\rm fire})$', labelpad= 30, rotation= 270, fontsize= 22)
    ax0.set_title(r'$\rm{Prior \,\, distribution}$', fontsize= 22);
    plt.savefig(plot_dir / 'fire_locations_prior.png', bbox_inches='tight', dpi= 200);


def plot_model(prior_xarr, lat_long_fire_grid, model, title, colorbar):
    plt_arr= [0, 2]
    extent = [-125, -102, 31, 49]
    central_lon = np.mean(extent[:2])
    central_lat = np.mean(extent[2:])

    fig= plt.figure(figsize=(12, 12), layout='constrained')
    gs = fig.add_gridspec(4, 4)
    lindx= 0

    for i in range(len(plt_arr)):
        for j in range(len(plt_arr)):
            ax= fig.add_subplot(gs[plt_arr[i]:plt_arr[i]+2, plt_arr[j]:plt_arr[j]+2], projection=ccrs.PlateCarree())
            ax.set_extent(extent);
            ax.add_feature(cfeature.LAND, edgecolor='black', facecolor= 'white');
            ax.add_feature(cfeature.STATES, edgecolor='black');

            pred_prob_xarr = xarray.load_dataarray(map_file(model, llmax_arr[lindx]))
            norm_prob_xarr= pred_prob_xarr.mean(axis= 0)/prior_xarr.mean(axis= 0)
            norm_prob_xarr= norm_prob_xarr/norm_prob_xarr.sum()

            CS= ax.pcolormesh(lat_long_fire_grid[0], lat_long_fire_grid[1], np.log10(norm_prob_xarr), vmin= -5.05, vmax= -3.55, cmap=plt.cm.inferno) #
            ax.set_title(r'$ t/t_{\rm max} =%.2f$'%llmax_arr[lindx], fontsize= 29);
            lindx+= 1

            gl= ax.gridlines(draw_labels=True);
            gl.xlabel_style = {'size': 24, 'color': 'black'}
            gl.ylabel_style = {'size': 24, 'color': 'black'}
            gl.top_labels = False
            gl.right_labels = False
            if i == 0:
                gl.bottom_labels = False
            if j == 1:
                gl.left_labels = False
            ax.set_aspect(1.2/1)
            if colorbar and i == 1 and j == 1:
                cax= fig.add_axes([ax.get_position().x1+0.12,ax.get_position().y0 + 0.08,0.02,ax.get_position().height + 0.24])
                cbar= fig.colorbar(CS, cax= cax)
                CS.set_clim(-5.05, -3.55)
                cbar.ax.tick_params(labelsize=20)
                cbar.set_label(r'$\log_{10}(r_j/\sum_k r_k)$', labelpad= 56, rotation= 270, fontsize= 25)
    plt.suptitle(title, fontsize=31)
    plt.savefig(plot_dir / f'{model}.png', bbox_inches='tight', dpi=200)


def plot_paths(fit_dir):
    pt_name_arr= ['Fire weather', 'Antecedent', 'Vegetation', 'Human', 'Topography']
    plt_arr= [0, 2]

    fig= plt.figure(figsize=(14, 10), layout='constrained')
    gs = fig.add_gridspec(4, 4)
    lindx= 0

    for i in range(len(plt_arr)):
        for j in range(len(plt_arr)):
            model = model_name(alpha_vals[lindx])
            tval_arr, lambda_arr = path_entries(fit_dir, model)
            lambda_vals= np.round(lambda_arr/np.max(lambda_arr), 3)
            w_sol_mat = sio.loadmat(fit_dir / model / 'coefficients.mat')['sol_w']

            ax= fig.add_subplot(gs[plt_arr[i]:plt_arr[i]+2, plt_arr[j]:plt_arr[j]+2])
            ax.scatter(lambda_vals, np.count_nonzero(w_sol_mat, axis= 0), color="#c6383a")
            ax.invert_xaxis()
            ax.set_ylim(-1, 30)
            for findx in range(len(tval_arr)):
                if tval_arr[findx] < 0:
                    continue
                ax.axvline(lambda_vals[tval_arr[findx]], c= 'black', ls= '--', lw= 2.5)
                if (alpha_vals[lindx] == 0.95) & (pt_name_arr[findx] == 'Vegetation'):
                    ax.text(lambda_vals[tval_arr[findx]] + 0.04, 18, r'%s'%pt_name_arr[findx], fontsize= 15, rotation= 90)
                elif (pt_name_arr[findx] == 'Antecedent'):
                    ax.text(lambda_vals[tval_arr[findx]] - 0.01, 4, r'%s'%pt_name_arr[findx], fontsize= 15, rotation= 90)
                else:
                    ax.text(lambda_vals[tval_arr[findx]] - 0.01, 18, r'%s'%pt_name_arr[findx], fontsize= 15, rotation= 90)
            if i == 0:
                ax.set_xticklabels([])
            if i == 1:
                ax.set_xlabel(r'$t / t_{\rm max}$', fontsize= 26)
            if j == 0:
                ax.set_ylabel(r'Number of non-zero coefficients', fontsize= 19)
            if j == 1:
                ax.set_yticklabels([])

            ax.tick_params(labeltop=False, top=True, labelright=False, right=True, which='both', labelsize= 22);
            ax.grid(visible=True, which='major', color='black', alpha=0.05, linestyle='-');
            ax.grid(visible=True, which='minor', color='black', alpha=0.01, linestyle='-');

            ax.set_title(r'$ \alpha =%.2f$'%alpha_vals[lindx], fontsize= 26);
            lindx+= 1
    plt.savefig(plot_dir / 'regularization_paths.pdf', bbox_inches='tight', dpi= 200);


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fits', type=Path, help='Directory containing the six models')
    fit_dir = select_fits(parser.parse_args().fits)
    wildfire_df, prior_xarr, lat_long_fire_grid = load_inputs()
    paper_maps(fit_dir, prior_xarr)
    plot_prior(wildfire_df, prior_xarr, lat_long_fire_grid, load_regions())
    for alpha in alpha_vals:
        plot_model(prior_xarr, lat_long_fire_grid, model_name(alpha),
                   r'$ \alpha = %.2f$' % alpha, alpha in (0.40, 0.05))
    plot_model(prior_xarr, lat_long_fire_grid, 'group_lasso', 'Non-overlapping group lasso', False)
    plot_model(prior_xarr, lat_long_fire_grid, 'infinity_norm', r'$l_\infty \, {\rm regularization}$', True)
    plot_paths(fit_dir)
    plt.close("all")


if __name__ == '__main__':
    main()
