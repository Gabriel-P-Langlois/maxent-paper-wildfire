function stop = convergence_criterion_nogl(num_iters,max_iters,...
                t,groups,diff,tol)
%CONVERGENCE_CRITERION_NOGL Check the non-overlapping group lasso stopping rule.
%   diff is the m-by-1 difference A' * p - Ed. t > 0 is the regularization
%   parameter and tol is the relative tolerance.
%   groups is a 2-by-G cell array (G >= 2) with names in row 1 and
%   disjoint feature index sets covering 1:m in row 2.
%   The scalar stop is true if num_iters reaches max_iters or if
%   num_iters >= 40 and every index set I in groups satisfies
%   norm(diff(I),2) <= sqrt(numel(I))*t*(1+tol).
    stop = 0;

    if(num_iters >= 40)
        stop = 1;
        G = length(groups);
        for g=1:G
            ind = groups{2,g};
            l = sqrt(length(ind));
            stop = stop*(norm(diff(ind),2) <= l*t*(1+tol));
        end
    end

    stop = stop || (num_iters >= max_iters);
end