function fit = script_maxent_inf(D,reg_path,method,screening,npdhgRestart)
%SCRIPT_MAXENT_INF Fit the infinity-norm wildfire model.
%   Pass D and reg_path from wildfire_fit_inputs and 'npdhg' or 'fista'.
%   Optional screening and npdhgRestart flags default to false.
%   See fit_wildfire_path for the returned solution arrays.
%   Original script by Gabriel Provencher Langlois.

if nargin < 4, screening = false; end
if nargin < 5, npdhgRestart = false; end

assert(ismember(string(method),["npdhg","fista"]),'Expected npdhg or fista.');
lambda_est = norm(D.Ed - D.X'*D.prior,1);
fit = fit_wildfire_path(D,reg_path,lambda_est,method,@solve,screening,'inf',npdhgRestart);
fit.name = 'linf';

    function [w,p,n,restarts,reason] = solve(w0,~,t,L,max_iters,tol)
        switch method
            case 'npdhg'
                theta = 0; tau = 2; sigma = 0.5/L;
                [w,p,n,restarts,reason] = npdhg_solver_inf(w0,D.prior,t, ...
                    D.X,tau,sigma,theta,D.Ed,max_iters,tol,npdhgRestart,L);
            case 'fista'
                tau = 1/L;
                [w,p,n,restarts,reason] = fista_solver_inf(w0,D.prior,t, ...
                    D.X,tau,0,0,D.Ed,max_iters,tol);
        end
    end
end
