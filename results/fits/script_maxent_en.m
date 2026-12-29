function fit = script_maxent_en(D,reg_path,method,alpha,screening,npdhgRestart)
%SCRIPT_MAXENT_EN Fit the elastic net wildfire model.
%   Pass D and reg_path from wildfire_fit_inputs, a method ('npdhg',
%   'fista' or 'cdescent') and the elastic net parameter alpha.
%   Screening defaults to true. Pass false to disable it.
%   Ridge (alpha = 0) skips screening. NPDHG uses adaptive restart by
%   default. Pass false for npdhgRestart to disable it.
%   See fit_wildfire_path for the returned solution arrays.
%   Original script by Gabriel Provencher Langlois.

if nargin < 5, screening = MaxentSettings.screening; end
if nargin < 6, npdhgRestart = MaxentSettings.npdhgRestart && strcmp(method,'npdhg'); end

% Preserve the original lower cutoff for the starting parameter.
lambda_est = norm(D.Ed - D.X'*D.prior,inf)/max(alpha,MaxentSettings.initialAlphaFloor);
fit = fit_wildfire_path(D,reg_path,lambda_est,method,[],screening,alpha,npdhgRestart);
fit.name = ['alpha=' num2str(alpha)];
end
