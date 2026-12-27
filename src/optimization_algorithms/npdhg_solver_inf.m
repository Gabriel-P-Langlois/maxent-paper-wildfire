

function [w_out,p_out,num_iters] = npdhg_solver_inf(w_in,pprior,...
t,A,tau,sigma,theta,Ed,max_iters,tol)
%NPDHG_SOLVER_INF Fit the infinity norm model by variable-step NPDHG.
%   A is n-by-m with row j equal to Phi(j) transposed. Ed is the
%   m-by-1 empirical feature mean. w_in is the m-by-1 initial dual
%   vector. t > 0 is the regularization parameter.
%   pprior is the n-by-1 vector of prior probabilities.
%   tau and sigma are the primal and dual step sizes. theta controls
%   extrapolation. All three update after each iteration.
%   max_iters caps the iteration count. tol is the relative tolerance
%   in the stopping test, which starts at iteration 40.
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

    % Update the dual variable -- linf prox update
    tmp2 = (pplus.'*A).' - Ed;
    wplus = proximal_operator_inf(w_in-sigma*tmp2,sigma*t);

    % Convergence check -- Check that the optimality condition of the
    % elastic net penalty is satisfied after enough iterations
    flag_convergence = ~convergence_criterion_inf(num_iters,max_iters,...
            t,tmp2,tol);

    % Increment parameters
    theta = 1/sqrt(1+tau); tau = theta*tau; sigma = sigma/theta;

    % Increment variables
    wminus = w_in; w_in = wplus;
end

% Final solutions
p_out = pplus;
w_out = wplus;
end