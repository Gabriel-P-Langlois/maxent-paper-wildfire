function folder = save_wildfire_fit(parent,fit,mask)
%SAVE_WILDFIRE_FIT Save one path in a new folder under parent.
%   fit is a driver result. mask is D.mask from wildfire_fit_inputs.

folder = fullfile(parent,wildfire_model_name(fit.name));
[ok,msg] = mkdir(folder);
assert(ok && isempty(msg),'Could not create a new fit directory at %s.',folder);
lambda = fit.lambda;
reshaped_sol_p = reshape_probability(fit.p,mask,numel(lambda));
sol_w = fit.w;
ind_threshold_groups = fit.groupEntry;
save(fullfile(folder,'regularization_path.mat'),'lambda');
save(fullfile(folder,'probabilities.mat'),'reshaped_sol_p');
save(fullfile(folder,'coefficients.mat'),'sol_w');
save(fullfile(folder,'group_entries.mat'),'ind_threshold_groups');

info = rmfield(fit,{'w','p','groupEntry','lambda'});
save(fullfile(folder,'run_info.mat'),'info');
fprintf('Saved %s. Iteration limits reached: %d.\n',folder, ...
    nnz(fit.atLimit));
end
