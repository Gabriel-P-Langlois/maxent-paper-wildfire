function fit = script_maxent_en(D,reg_path,method,alpha,screening,npdhgRestart)
%SCRIPT_MAXENT_EN Fit the elastic net wildfire model.
%   Pass D and reg_path from wildfire_fit_inputs, a method ('npdhg',
%   'fista' or 'cdescent') and the elastic net parameter alpha.
%   Optional screening and npdhgRestart flags default to false.
%   See fit_wildfire_path for the returned solution arrays.
%   Original script by Gabriel Provencher Langlois.

if nargin < 5, screening = false; end
if nargin < 6, npdhgRestart = false; end

% Preserve the original lower cutoff for the starting parameter.
lambda_est = norm(D.Ed - D.X'*D.prior,inf)/max(alpha,0.05);
fit = fit_wildfire_path(D,reg_path,lambda_est,method,@solve,screening,alpha,npdhgRestart);
fit.name = ['alpha=' num2str(alpha)];

    function [w,p,n,restarts,reason] = solve(w0,p0,t,L,max_iters,tol)
        switch method
            case 'npdhg'
                if alpha > 0.55
                    theta = 0; tau = 2; sigma = 0.5/L;
                    [w,p,n,restarts,reason] = npdhg_solver_en_sublinear(w0,D.prior,t,alpha, ...
                        D.X,tau,sigma,theta,D.Ed,max_iters,tol,npdhgRestart,L);
                else
                    mu = (1-alpha)*t*0.5/L;
                    theta = 1-mu*(sqrt(1+2/mu) - 1);
                    tau = (1-theta)/theta;
                    sigma = (1-theta)/(theta*(1-alpha)*t);
                    [w,p,n,restarts,reason] = npdhg_solver_en_linear(w0,D.prior,t,alpha, ...
                        D.X,tau,sigma,theta,D.Ed,max_iters,tol,npdhgRestart,L);
                end
            case 'fista'
                tau = 1/L;
                mu = (1-alpha)*t;
                q = tau*mu/(1+tau*mu);
                [w,p,n,restarts,reason] = fista_solver_en(w0,D.prior,t,alpha, ...
                    D.X,tau,mu,q,D.Ed,max_iters,tol);
            case 'cdescent'
                restarts = 0;
                [w,p,n,reason] = cdescent_solver_en(w0,p0,t,alpha,D.X,D.Ed, ...
                    max_iters,tol,D.prior);
        end
    end
end
