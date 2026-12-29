function [stop,passed,gibbs] = convergence_criterion_inf(num_iters,max_iters,...
                t,diff,tol,w,p,A,pprior)
%CONVERGENCE_CRITERION_INF Check the infinity norm stopping rule.
%   diff is the m-by-1 difference A' * p - Ed. t > 0 is the regularization
%   parameter. From iteration 40, check the dual L1 bound. With the
%   returned pair, also check the scaled supporting equality at nonzero
%   w and the Gibbs L1 error against tol. All calls stop at max_iters.
%   Pass [] for both counters to check a recovered pair directly.
%   passed distinguishes convergence from an unsuccessful final check.
%   gibbs is the normalized distribution at w when checked, else [].
    gibbs = [];
    final = ~isempty(num_iters) && num_iters >= max_iters;
    if ~isempty(num_iters) && num_iters < MaxentSettings.firstCheck && ~final
        stop = false;
        passed = false;
        return
    end

    if nargin == 5
        passed = norm(diff,1) <= t*(1+tol);
        stop = passed || final;
        return
    end
    z = -diff/t;
    scale = norm(w,inf);
    ok = norm(z,1)-1 <= tol && ...
           (scale == 0 || abs(dot(z,w)/scale-1) <= tol);
    % Evaluate both conditions at the cap, even if the first one fails.
    if final || isempty(num_iters) || ok
        [gibbsOK,gibbs] = gibbs_condition(w,p,A,pprior,tol);
        passed = ok && gibbsOK;
    else
        passed = false;
    end
    stop = passed || final;
end
