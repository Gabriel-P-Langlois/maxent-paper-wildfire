function [w_out,p_out,num_iters] = npdhg_solver_nogl(w_in,pprior,...
t,groups,A,tau,sigma,theta,Ed,max_iters,tol)
%NPDHG_SOLVER_NOGL Fit the non-overlapping group lasso model by variable-step NPDHG.
%   A is n-by-m with row j equal to Phi(j) transposed. Ed is the
%   m-by-1 empirical feature mean. w_in is the m-by-1 initial dual
%   vector. t > 0 is the regularization parameter.
%   pprior is the n-by-1 vector of prior probabilities.
%   groups is a 2-by-G cell array (G >= 2) with names in row 1 and
%   disjoint feature index sets covering 1:m in row 2.
%   tau and sigma are the primal and dual step sizes. theta controls
%   extrapolation. All three update after each iteration.
%   max_iters caps the iteration count. From iteration 40, tol bounds
%   both the scaled subgradient error and the Gibbs L1 error.
%   w_out is the final m-by-1 coefficient vector. p_out is the n-by-1
%   probability vector from the last primal update.
%   num_iters counts completed iterations.

% Auxiliary variables, factors and variables
num_iters = 0; 
flag_convergence = true(1);
wminus = w_in; wplus = w_in; tmp = w_in;

% Main algorithm
while (flag_convergence)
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
    flag_convergence = ~convergence_criterion_nogl(num_iters,max_iters,...
            t,groups,tmp2,tol,wplus,pplus,A,pprior);

    % Increment parameters
    theta = 1/sqrt(1+tau); tau = theta*tau; sigma = sigma/theta;

    % Increment variables
    wminus = w_in; w_in = wplus;
end

% Final solutions
p_out = pplus;
w_out = wplus;
end