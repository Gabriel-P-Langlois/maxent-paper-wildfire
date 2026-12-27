function reshaped_sol_p = reshape_probability(sol_p,ind_nan_months,l_max)
%RESHAPE_PROBABILITY Restore missing grid cells along a path.
%   sol_p contains n retained cells by l_max path points. The logical
%   mask ind_nan_months is true at excluded cells and has n false entries.
%   reshaped_sol_p is numel(ind_nan_months)-by-l_max, with NaNs inserted
%   in each column using the column-major order of ind_nan_months.

% Quantities
nan_ind = ind_nan_months(:);
n_ind = length(nan_ind);
n_solp = size(sol_p,1);
n_diff = n_ind - n_solp;

reshaped_sol_p = [sol_p;zeros(n_diff,l_max)];

% Set NaN and non-NaN values
for k=1:1:l_max
    reshaped_sol_p(~nan_ind,k) = reshaped_sol_p(1:n_solp,k);
    reshaped_sol_p(nan_ind,k) = nan;
end
end