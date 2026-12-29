function fit = script_maxent_nogl(D,reg_path,method,screening,npdhgRestart)
%SCRIPT_MAXENT_NOGL Fit the non-overlapping group lasso wildfire model.
%   Pass D and reg_path from wildfire_fit_inputs and 'npdhg' or 'fista'.
%   Screening defaults to true. Pass false to disable it.
%   NPDHG uses adaptive restart by default. Pass false for npdhgRestart
%   to disable it.
%   See fit_wildfire_path for the returned solution arrays.
%   Original script by Gabriel Provencher Langlois.

if nargin < 4, screening = MaxentSettings.screening; end
if nargin < 5, npdhgRestart = MaxentSettings.npdhgRestart && strcmp(method,'npdhg'); end

assert(ismember(string(method),["npdhg","fista"]),'Expected npdhg or fista.');
discrepancy = D.Ed - D.X'*D.prior;
lambda_est = 0;
for i = 1:size(D.groups,2)
    ind = D.groups{2,i};
    lambda_est = max(lambda_est,norm(discrepancy(ind),2)/sqrt(length(ind)));
end
fit = fit_wildfire_path(D,reg_path,lambda_est,method,[],screening,'nogl',npdhgRestart);
fit.name = 'nogl';
end
