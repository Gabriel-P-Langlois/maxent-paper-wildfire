function stop = convergence_criterion_inf(num_iters,max_iters,...
                t,diff,tol)
%CONVERGENCE_CRITERION_INF Check the infinity norm stopping rule.
%   diff is the m-by-1 difference A' * p - Ed. t > 0 is the regularization
%   parameter and tol is the relative tolerance.
%   The scalar stop is true if num_iters reaches max_iters or if
%   num_iters >= 40 and norm(diff,1) <= t*(1+tol).
    stop = ((num_iters >= 40) && (norm(diff,1) <= ...
            t*(1 + tol))) || (num_iters >= max_iters);
end