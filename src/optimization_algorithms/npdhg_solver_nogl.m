function [w_out,p_out,num_iters,restarts,reason,gibbs] = npdhg_solver_nogl(w_in,pprior,...
t,groups,A,tau,sigma,theta,Ed,max_iters,tol,restart,L)
%NPDHG_SOLVER_NOGL Fit the non-overlapping group lasso model by variable-step NPDHG.
%   A is n-by-m with row j equal to Phi(j) transposed. Ed is the
%   m-by-1 empirical feature mean. w_in is the m-by-1 initial dual
%   vector. t > 0 is the regularization parameter.
%   pprior is the n-by-1 vector of prior probabilities.
%   groups is a 2-by-G cell array (G >= 1) with names in row 1 and
%   disjoint feature index sets covering 1:m in row 2.
%   tau and sigma are the primal and dual step sizes. theta controls
%   extrapolation. All three update after each iteration.
%   max_iters caps the iteration count. From iteration 40, tol bounds
%   both the scaled subgradient error and the Gibbs L1 error.
%   w_out is the final m-by-1 coefficient vector. p_out is the n-by-1
%   probability vector from the last primal update.
%   num_iters counts completed iterations.
%   gibbs is the normalized Gibbs law at w_out from the final check.
%   reason is "solver_test" on success, including at max_iters, or
%   "iteration_limit_reached" if the final pair fails the tests.
%   Pass true for adaptive restart (default false). restarts counts
%   accepted restarts. L is an optional upper bound on the maximum
%   squared row norm of A. The path driver supplies its precomputed bound.

if nargin < 12, restart = MaxentSettings.directNpdhgRestart; end
restarts = 0;
if restart
    if nargin < 13, L = max(sum(A.^2,2)); end
    validateattributes(L,{'double'},{'real','scalar','finite','positive'});
    h = 1/L;
    tau0 = tau; sigma0 = sigma; theta0 = theta;
    lastZ = []; bound = [];
end

% Auxiliary variables, factors and variables
num_iters = 0; 
stop = false;
wminus = w_in; wplus = w_in; tmp = w_in;

% Main algorithm
while ~stop
    % Update counter
    num_iters = num_iters + 1;

    % Update the primal variable
    tmp = (tmp + tau*(w_in + theta*(w_in-wminus)))/(1+tau);
    u = A*tmp;

    pplus = pprior.*exp(u-max(u)); 
    pplus = pplus/sum(pplus);

    % Update the dual variable -- NOGL update
    tmp2 = (pplus.'*A).' - Ed;
    wplus = proximal_operator_nogl(w_in-sigma*tmp2,sigma*t,groups);

    % Check both optimality conditions at (wplus,pplus).
    [stop,passed,gibbs] = convergence_criterion_nogl(num_iters,max_iters,...
            t,groups,tmp2,tol,wplus,pplus,A,pprior);

    if restart && ~stop
        z = proximal_operator_nogl(tmp-h*tmp2,h*t,groups);
        [reset,lastZ,bound] = npdhg_restart(tmp,z,h,lastZ,bound);
        if reset
            restarts = restarts+1;
            w_in = z; wminus = z; tmp = z;
            tau = tau0; sigma = sigma0; theta = theta0;
            continue
        end
    end

    % Increment parameters
    theta = 1/sqrt(1+tau); tau = theta*tau; sigma = sigma/theta;

    % Increment variables
    wminus = w_in; w_in = wplus;
end

% Final solutions
reason = "solver_test";
if ~passed, reason = "iteration_limit_reached"; end
p_out = pplus;
w_out = wplus;
end