function [w,p,num_iters] = maxent_example
%MAXENT_EXAMPLE Fit a two-cell elastic net model from zero coefficients.
%   [w,p,num_iters] returns the two coefficients and probabilities as
%   column vectors, and the number of FISTA iterations.

A = eye(2);
pprior = [0.4; 0.6];
alpha = 0.15;
t = 1;

% Choose the empirical mean so the optimum has equal probabilities.
% The log odds contributed by the coefficients cancel the prior log odds.
wStar = 0.5*log(1.5)*[1; -1];
Ed = [0.5; 0.5] + t*(alpha*sign(wStar) + (1-alpha)*wStar);

tau = 1;  % A is the identity.
mu = (1-alpha)*t;
q = tau*mu/(1+tau*mu);
[w,p,num_iters] = fista_solver_en(zeros(2,1),pprior,t,alpha,A, ...
    tau,mu,q,Ed,MaxentSettings.maxIters,MaxentSettings.tightTol);
end
