function [D,reg_path] = wildfire_fit_inputs
%WILDFIRE_FIT_INPUTS Verify and prepare the data and the paper's 141-point grid.
%   D.X has one row per retained cell-month and one column per feature.
%   D.prior and D.Ed are the prior and empirical feature mean column vectors.
%   D.empirical is the empirical distribution used for screening.
%   D.mask marks missing cells and D.groups contains the feature groups.
%   reg_path is the row vector of normalized regularization parameters.

verify_wildfire_inputs;
[D.X,D.prior,D.Ed,~,~,~,D.mask,D.groups,D.empirical] = prepare_wildfire_data;
reg_path = [1 - (0:50)/100, 0.5 - (1:90)/200];
end
