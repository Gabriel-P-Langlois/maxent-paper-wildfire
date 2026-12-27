function stop = convergence_criterion_inf(num_iters,max_iters,...
                t,diff,tol,w,p,A,pprior)
%CONVERGENCE_CRITERION_INF Check the infinity norm stopping rule.
%   diff is the m-by-1 difference A' * p - Ed. t > 0 is the regularization
%   parameter. From iteration 40, check the dual L1 bound. With the
%   returned pair, also check the scaled supporting equality at nonzero
%   w and the Gibbs L1 error against tol. All calls stop at max_iters.
    stop = num_iters >= max_iters;
    if stop || num_iters < 40
        return
    end

    if nargin == 5
        stop = norm(diff,1) <= t*(1+tol);
        return
    end
    z = -diff/t;
    scale = norm(w,inf);
    stop = norm(z,1)-1 <= tol && ...
           (scale == 0 || abs(dot(z,w)/scale-1) <= tol) && ...
           gibbs_condition(w,p,A,pprior,tol);
end
