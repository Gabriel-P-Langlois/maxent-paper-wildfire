function fit = script_maxent_inf(D,reg_path,method)
%SCRIPT_MAXENT_INF Fit the infinity-norm wildfire model.
%   Pass D and reg_path from wildfire_fit_inputs and 'npdhg' or 'fista'.
%   See fit_wildfire_path for the returned solution arrays.
%   Original script by Gabriel Provencher Langlois.

assert(ismember(string(method),["npdhg","fista"]),'Expected npdhg or fista.');
lambda_est = norm(D.Ed - D.X'*D.prior,1);
fit = fit_wildfire_path(D,reg_path,lambda_est,method,@solve);
fit.name = 'linf';

    function [w,p,n] = solve(w0,~,t,L,max_iters,tol)
        switch method
            case 'npdhg'
                theta = 0; tau = 2; sigma = 0.5/L;
                [w,p,n] = npdhg_solver_inf(w0,D.prior,t, ...
                    D.X,tau,sigma,theta,D.Ed,max_iters,tol);
            case 'fista'
                tau = 1/L;
                [w,p,n] = fista_solver_inf(w0,D.prior,t, ...
                    D.X,tau,0,0,D.Ed,max_iters,tol);
        end
    end
end
