function [mat_annual,pprior,Ed,n0,n1,name_features,...
    ind_nan_months,groups] = prepare_wildfire_data(file,priorFile)
%PREPARE_WILDFIRE_DATA Prepare features and probabilities for the wildfire fits.
%   With no arguments, read data/local/clim_fire_freq_12km_w2020_data.h5
%   and data/pred_fire_masked_prob_all_mons.h5 from the repository root.
%   Alternatively, file and priorFile specify the two HDF5 paths in order.
%   mat_annual is the n-by-35 matrix A of scaled monthly features averaged
%   over years. pprior is the n-by-1 prior over retained cell-months.
%   Ed is the 35-by-1 empirical feature mean. n0 and n1 count retained
%   cell-months without and with fire, respectively, so n = n0 + n1.
%   name_features lists 35 names. ind_nan_months is the 32240-by-12
%   logical mask of excluded cells. groups is a 2-by-5 cell array with
%   group names in row 1 and feature indices in row 2.

%% Data extraction
if nargin == 0
    root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    file = fullfile(root,'data','local','clim_fire_freq_12km_w2020_data.h5');
    priorFile = fullfile(root,'data','pred_fire_masked_prob_all_mons.h5');
elseif nargin ~= 2
    error('Specify both HDF5 files or neither.');
end
prior = double(h5read(priorFile,'/df/block0_values')).';
ind_nan_months = isnan(prior);
pprior = prior(~ind_nan_months);
pprior = pprior(:);

% Remove Solar, Elev, RH, Ant_RH, CAPE Ant_Tmax, FFWI_max3, Delta_T
% Avgprec_3mo, AvgVPD_4mo, and RH_min3 features.
drop = [4 6 7 9 11 12 13 14 30 35 38];
names0 = h5read(file,'/df/block0_items');
names1 = h5read(file,'/df/block1_items');
name_features = [names0(:); names1(:)];
name_features(drop) = [];

% Extract the groups (names + features)
groups{1,1} = 'Fire';
groups{1,2} = 'Antecedent';
groups{1,3} = 'Vegetation';
groups{1,4} = 'Human';
groups{1,5} = 'Topography';

groups{2,1} = [1,2,3,4,5,7,8,14,15,16,17,18,19,23,24,27];
groups{2,2} = [6,12,13,22,25,28,32];
groups{2,3} = [26,29,30,35];
groups{2,4} = [9,10,11,31,33,34];
groups{2,5} = [20,21];

%% Data processing I: Annual averaging and features preparation
% Read one year at a time. Convert both predictor blocks before combining
% them so that the single-precision block cannot reduce the precision.
cellsPerYear = numel(prior);
info = h5info(file,'/df/block0_values');
nb_years = info.Dataspace.Size(2)/cellsPerYear;
assert(nb_years == 37 && isequal(size(prior),[32240 12]), ...
    'Expected 37 years of predictors and 12 monthly prior grids.');
mat_annual = zeros(numel(pprior),35);
fire_indicators = zeros(numel(pprior),1);
for year = 1:nb_years
    first = [1 1+(year-1)*cellsPerYear];
    b0 = double(h5read(file,'/df/block0_values',first,[38 cellsPerYear])).';
    b1 = double(h5read(file,'/df/block1_values',first,[8 cellsPerYear])).';
    data = double(h5read(file,'/df/block2_values',first,[5 cellsPerYear])).';
    valid = ~isnan(b0(:,1));
    assert(isequal(~valid,ind_nan_months(:)),'Predictor and prior masks differ.');
    if year == 1
        data_info = data(valid,:);
    end
    block = [b0(valid,:) b1(valid,:)];
    block(:,drop) = [];
    mat_annual = mat_annual + block;
    fire_indicators = fire_indicators + data(valid,1);
end
mat_annual = mat_annual/nb_years;

% Separate data with fires and those with no fire.
ind_fire_yes = (fire_indicators >= 1);

% Compute the number of background and presence-only data points
n0 = length(ind_fire_yes(~ind_fire_yes));
n1 = length(ind_fire_yes(ind_fire_yes));

% Scale the features
max_amat_annual = max(mat_annual);
min_amat_annual = min(mat_annual);
mat_annual = (mat_annual - min_amat_annual)./...
    (max_amat_annual-min_amat_annual);

% Select subarray of regional indices for the first year only
reg_indices_annual = data_info(:,3);

%% Data processing II: Compute the prior distribution
% Set gridcells that did not observe a fire to an insignificant 
% but nonzero probablity.
pprior(pprior == 0) = min(pprior((pprior ~= 0)))/10;
pprior = pprior/sum(pprior);


%% Data processing III: Compute the empirical distribution
% Note: region labeled as 0 in the data is region labeled as 1 in the code.
% n1_r == nb of grid points with a fire within the region i.

r = double(max(reg_indices_annual)+1);
nr = zeros(r,1);
pempirical_r = zeros(r,1); pempirical = zeros(n0+n1,1); sum_pempirical = 0;

% Compute empirical probabilities per region then normalize
for i=1:r
    nr(i) = double(sum(reg_indices_annual == i-1));
    n1_r = length(unique(data_info(and(ind_fire_yes, (reg_indices_annual == i-1)),[2,4:5]),'rows'));
    pempirical_r(i) = (1/(nr(i)));
    sum_pempirical = sum_pempirical + pempirical_r(i)*n1_r;
end
pempirical_r = pempirical_r/sum_pempirical;

for i=1:r
    pempirical(and(reg_indices_annual == i-1,ind_fire_yes),:) = pempirical_r(i);
end

% Compute empirical features
Ed = mat_annual'*pempirical;
end
