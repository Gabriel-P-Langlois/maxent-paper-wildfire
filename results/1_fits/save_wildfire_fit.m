function folder = save_wildfire_fit(parent,fit,mask)
%SAVE_WILDFIRE_FIT Save one path in a new folder under parent.
%   fit is a driver result. mask is D.mask from wildfire_fit_inputs.

folder = fullfile(parent,sprintf('%s_%s_%d',fit.name,fit.method,numel(fit.lambda)));
[ok,msg] = mkdir(folder);
assert(ok && isempty(msg),'Could not create a new fit directory at %s.',folder);
suffix = [fit.name ',min_path=' num2str(fit.min_path) '.mat'];
% The original infinity-norm coefficient and threshold files use "linf=".
coeffSuffix = strrep(suffix,'linf,','linf=,');
lambda = fit.lambda;
reshaped_sol_p = reshape_probability(fit.p,mask,numel(lambda));
sol_w = fit.w;
ind_threshold_groups = fit.groupEntry;
save(fullfile(folder,['reg_path_' suffix]),'lambda');
save(fullfile(folder,['p_sol_' suffix]),'reshaped_sol_p');
save(fullfile(folder,['w_sol_' coeffSuffix]),'sol_w');
save(fullfile(folder,['threshold_vals_' coeffSuffix]),'ind_threshold_groups');

info = rmfield(fit,{'w','p','groupEntry','lambda'});
save(fullfile(folder,'run_info.mat'),'info');
fprintf('Saved %s. Iteration limits reached: %d.\n',folder, ...
    nnz(fit.reason=="iteration_limit_reached"));
end
