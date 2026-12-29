function [w_out,p_out,num_iters,restarts,reason,gibbs] = fista_solver_en(w_in,pprior,t,...
    alpha,A,tau,mu,q,Ed,max_iters,tol,restart)
%FISTA_SOLVER_EN Fit the elastic net model by FISTA.
%   A is n-by-m with row j equal to Phi(j) transposed. Ed is the
%   m-by-1 empirical feature mean. w_in is the m-by-1 initial dual
%   vector. t > 0 is the regularization parameter.
%   pprior is the n-by-1 vector of prior probabilities.
%   alpha is the elastic net mixing parameter in [0,1].
%   tau is the step size. Set mu = (1-alpha)*t and q = tau*mu/(1+tau*mu).
%   max_iters caps the iteration count. From iteration 40, tol bounds
%   both the scaled subgradient error and the Gibbs L1 error.
%   w_out is the final m-by-1 coefficient vector. p_out is the n-by-1
%   probability vector at the last extrapolated point.
%   num_iters counts completed iterations.
%   gibbs is the normalized Gibbs law at w_out from the final check.
%   reason is "solver_test" on success, including at max_iters, or
%   "iteration_limit_reached" if the final pair fails the tests.
%   Adaptive gradient restart is on by default. Pass false to disable it.
%   restarts counts momentum resets.

    if nargin < 12
        restart = MaxentSettings.fistaRestart;
    end
    restarts = 0;

    % Auxiliary variables, factors and variables
    num_iters = 0; 
    stop = false;

    % Initial quantities
    tk = 1;
    w_minus = w_in; wplus = w_in;

    while ~stop
        % Update counter
        num_iters = num_iters + 1;

        % Stepsies
        tkplus = 0.5*(1-q*(tk^2) + sqrt((1-q*(tk^2))^2 + 4*(tk^2)));
        beta = ((tk-1)/tkplus)*(1+mu*tau*(1-tkplus));

        % Compute next extragradient step
        yk = w_in + beta*(w_in-w_minus);

        % Evaluate probability from the extragradient step
        u = A*yk;
        pplus = pprior.*exp(u-max(u));
        pplus = pplus/sum(pplus);

        % Evaluate argument of the elastic net proximal operator
        tmp = (pplus.'*A).' - Ed;

        % Compute the EN proximal operator
        wplus = proximal_operator_en(yk - tau*(tmp),t*tau,alpha);

        % Check both optimality conditions at (wplus,pplus).
        [stop,passed,gibbs] = convergence_criterion_en(num_iters,...
            max_iters,t,alpha,wplus,tmp,tol,pplus,A,pprior);

        % O'Donoghue and Candes, Eq. (12). Keep wplus and reset momentum.
        if restart && (yk-wplus).'*(wplus-w_in) > 0
            tk = 1;
            restarts = restarts + 1;
        else
            tk = tkplus;
        end
        w_minus = w_in; w_in = wplus;

    end

    % Final solutions
    reason = "solver_test";
    if ~passed, reason = "iteration_limit_reached"; end
    p_out = pplus;
    w_out = wplus;
end

