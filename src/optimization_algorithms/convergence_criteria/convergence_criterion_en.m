function stop = convergence_criterion_en(num_iters,max_iters,...
                t,alpha,w,diff,tol,p,A,pprior)
%CONVERGENCE_CRITERION_EN Check the elastic net stopping rule.
%   diff is the m-by-1 difference A' * p - Ed. t > 0 is the regularization
%   parameter and alpha is the elastic net weight. w is m-by-1.
%   From iteration 40, check the scaled subgradient and Gibbs L1 errors
%   against tol. The seven-argument call retains the coordinate descent
%   norm bound. All calls stop at max_iters.
    stop = num_iters >= max_iters;
    if stop || num_iters < 40
        return
    end

    if nargin == 7
        stop = norm((1-alpha)*t*w + diff,inf) <= alpha*t*(1+tol);
        return
    end

    r = -diff - t*(1-alpha)*w;
    if alpha == 0
        % The smooth penalty has no L1 term. Scale by t.
        ok = norm(r,inf)/t <= tol;
    else
        z = r/(t*alpha);
        active = w ~= 0;
        ok = all(abs(z(~active))-1 <= tol) && ...
             all(abs(z(active)-sign(w(active))) <= tol);
    end
    stop = ok && gibbs_condition(w,p,A,pprior,tol);
end
