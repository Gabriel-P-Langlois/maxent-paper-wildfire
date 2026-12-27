function stop = convergence_criterion_en(num_iters,max_iters,...
                t,alpha,w,diff,tol)
%CONVERGENCE_CRITERION_EN Check the elastic net stopping rule.
%   diff is the m-by-1 difference A' * p - Ed. t > 0 is the regularization
%   parameter and tol is the relative tolerance.
%   w is the m-by-1 dual iterate and alpha is the elastic net weight.
%   The scalar stop is true if num_iters reaches max_iters or if
%   num_iters >= 40 and norm((1-alpha)*t*w + diff,inf) <= alpha*t*(1+tol).
    stop = ((num_iters >= 40) && (norm((1-alpha)*t*w + diff,inf) <= ...
            alpha*t*(1 + tol))) || (num_iters >= max_iters);
end