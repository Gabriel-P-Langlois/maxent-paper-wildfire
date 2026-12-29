function fit = script_maxent_inf(D,reg_path,method,screening,npdhgRestart)
%SCRIPT_MAXENT_INF Fit the infinity-norm wildfire model.
%   Pass D and reg_path from wildfire_fit_inputs and 'npdhg' or 'fista'.
%   Screening defaults to true. Pass false to disable it.
%   NPDHG uses adaptive restart by default. Pass false for npdhgRestart
%   to disable it.
%   See fit_wildfire_path for the returned solution arrays.
%   Original script by Gabriel Provencher Langlois.

if nargin < 4, screening = MaxentSettings.screening; end
if nargin < 5, npdhgRestart = MaxentSettings.npdhgRestart && strcmp(method,'npdhg'); end

assert(ismember(string(method),["npdhg","fista"]),'Expected npdhg or fista.');
lambda_est = norm(D.Ed - D.X'*D.prior,1);
fit = fit_wildfire_path(D,reg_path,lambda_est,method,[],screening,'inf',npdhgRestart);
fit.name = 'linf';
end
