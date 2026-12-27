function [w_out,p_out,num_iters] = fista_solver_nogl(w_in,pprior,t,groups,...
    A,tau,mu,q,Ed,max_iters,tol)
%FISTA_SOLVER_NOGL Fit the non-overlapping group lasso model by FISTA.
%   A is n-by-m with row j equal to Phi(j) transposed. Ed is the
%   m-by-1 empirical feature mean. w_in is the m-by-1 initial dual
%   vector. t > 0 is the regularization parameter.
%   pprior is the n-by-1 vector of prior probabilities.
%   groups is a 2-by-G cell array (G >= 2) with names in row 1 and
%   disjoint feature index sets covering 1:m in row 2.
%   tau is the step size. Set mu = q = 0 for this penalty.
%   max_iters caps the iteration count. tol is the relative tolerance
%   in the stopping test, which starts at iteration 40.
%   w_out is the final m-by-1 coefficient vector. p_out is the n-by-1
%   probability vector at the last extrapolated point.
%   num_iters counts completed iterations.

    % Auxiliary variables, factors and variables
    num_iters = 0; 
    flag_convergence = true(1);

    % Initial quantities
    tk = 1;
    w_minus = w_in; wplus = w_in;

    while (flag_convergence)
        % Update counter
        num_iters = num_iters + 1;

        % Steps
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

        % Compute the non-overlapping group lasso proximal operator
        wplus = proximal_operator_nogl(yk - tau*(tmp),t*tau,groups);

        % Convergence check -- Check that the optimality condition of the
        % elastic net penalty is satisfied after enough iterations
        flag_convergence = ~convergence_criterion_nogl(num_iters,max_iters,...
                t,groups,tmp,tol);

        % Increment
        tk = tkplus;
        w_minus = w_in; w_in = wplus;

    end

    % Final solutions
    p_out = pplus;
    w_out = wplus;
end