function [w,p,num_iters] = maxent_example
%MAXENT_EXAMPLE Fit a two-cell elastic net model from zero coefficients.
%   [w,p,num_iters] returns the two coefficients and probabilities as
%   column vectors, and the number of NPDHG iterations.

A = eye(2);
pprior = [0.4; 0.6];
alpha = 0.15;
t = 1;

% Choose the empirical mean so the optimum has equal probabilities.
% The log odds contributed by the coefficients cancel the prior log odds.
wStar = 0.5*log(1.5)*[1; -1];
Ed = [0.5; 0.5] + t*(alpha*sign(wStar) + (1-alpha)*wStar);

S = struct('model','en','method','npdhg','alpha',alpha, ...
    'npdhgRestart',MaxentSettings.npdhgRestart);
D = struct('X',A,'prior',pprior,'Ed',Ed);
L = max(sum(A.^2,2));
[w,p,num_iters] = solve_maxent(S,D,L,zeros(2,1),pprior,t, ...
    MaxentSettings.maxIters,MaxentSettings.tightTol);
end
