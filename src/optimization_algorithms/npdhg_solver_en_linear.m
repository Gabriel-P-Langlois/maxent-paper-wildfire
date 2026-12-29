function [w_out,p_out,num_iters,restarts,reason,gibbs] = npdhg_solver_en_linear(w_in,pprior,...
    t,alpha,A,tau,sigma,theta,Ed,max_iters,tol,restart,L)
%NPDHG_SOLVER_EN_LINEAR Fit the elastic net model by fixed-step NPDHG.
%   A is n-by-m with row j equal to Phi(j) transposed. Ed is the
%   m-by-1 empirical feature mean. w_in is the m-by-1 initial dual
%   vector. t > 0 is the regularization parameter.
%   pprior is the n-by-1 vector of prior probabilities.
%   alpha is the elastic net mixing parameter in [0,1].
%   tau and sigma are the primal and dual step sizes. theta controls
%   extrapolation. All three stay fixed.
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
    m = length(w_in);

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
    
        % Evaluate argument of the elastic net proximal operator
        tmp2 = (pplus.'*A).' - Ed;

        % Compute the EN proximal operator
        wplus = proximal_operator_en(w_in-sigma*tmp2,sigma*t,alpha);
    
        % Check both optimality conditions at (wplus,pplus).
        [stop,passed,gibbs] = convergence_criterion_en(num_iters,...
            max_iters,t,alpha,wplus,tmp2,tol,pplus,A,pprior);
    
        if restart && ~stop
            z = proximal_operator_en(tmp-h*tmp2,h*t,alpha);
            [reset,lastZ,bound] = npdhg_restart(tmp,z,h,lastZ,bound);
            if reset
                restarts = restarts+1;
                w_in = z; wminus = z; tmp = z;
                tau = tau0; sigma = sigma0; theta = theta0;
                continue
            end
        end

        % Increment variables
        wminus = w_in; w_in = wplus;
    end
    
    % Final solutions
    reason = "solver_test";
    if ~passed, reason = "iteration_limit_reached"; end
    p_out = pplus;
    w_out = wplus;
end
