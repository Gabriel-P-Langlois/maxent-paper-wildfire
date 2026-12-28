function fit = script_maxent_nogl(D,reg_path,method,screening,npdhgRestart)
%SCRIPT_MAXENT_NOGL Fit the non-overlapping group lasso wildfire model.
%   Pass D and reg_path from wildfire_fit_inputs and 'npdhg' or 'fista'.
%   Optional screening and npdhgRestart flags default to false.
%   See fit_wildfire_path for the returned solution arrays.
%   Original script by Gabriel Provencher Langlois.

if nargin < 4, screening = false; end
if nargin < 5, npdhgRestart = false; end

assert(ismember(string(method),["npdhg","fista"]),'Expected npdhg or fista.');
lambda_est = 0;
for i = 1:size(D.groups,2)
    ind = D.groups{2,i};
    lambda_est = max(lambda_est,norm(D.Ed(ind) - D.X(:,ind)'*D.prior,2) ...
        /sqrt(length(ind)));
end
fit = fit_wildfire_path(D,reg_path,lambda_est,method,@solve,screening,'nogl',npdhgRestart);
fit.name = 'nogl';

    function [w,p,n,restarts,reason] = solve(w0,~,t,L,max_iters,tol)
        switch method
            case 'npdhg'
                theta = 0; tau = 2; sigma = 0.5/L;
                [w,p,n,restarts,reason] = npdhg_solver_nogl(w0,D.prior,t,D.groups, ...
                    D.X,tau,sigma,theta,D.Ed,max_iters,tol,npdhgRestart,L);
            case 'fista'
                tau = 1/L;
                [w,p,n,restarts,reason] = fista_solver_nogl(w0,D.prior,t,D.groups, ...
                    D.X,tau,0,0,D.Ed,max_iters,tol);
        end
    end
end
