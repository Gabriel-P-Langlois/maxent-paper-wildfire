function [stop,passed,gibbs,u] = convergence_criterion_en(num_iters,max_iters,...
                t,alpha,w,diff,tol,p,A,pprior)
%CONVERGENCE_CRITERION_EN Check the elastic net stopping rule.
%   diff is the m-by-1 difference A' * p - Ed. t > 0 is the regularization
%   parameter and alpha is the elastic net weight. w is m-by-1.
%   From iteration 40, check the scaled subgradient and Gibbs L1 errors
%   against tol. The seven-argument call checks the norm bound alone.
%   All calls stop at max_iters.
%   Pass [] for both counters to check a recovered pair directly.
%   passed distinguishes convergence from an unsuccessful final check.
%   gibbs is the normalized distribution at w when checked, else [].
%   u is the product A*w for a coordinate descent restart.
    gibbs = [];
    u = [];
    final = ~isempty(num_iters) && num_iters >= max_iters;
    if ~isempty(num_iters) && num_iters < MaxentSettings.firstCheck && ~final
        stop = false;
        passed = false;
        return
    end

    if nargin == 7
        passed = norm((1-alpha)*t*w + diff,inf) <= alpha*t*(1+tol);
        stop = passed || final;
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
    % Evaluate both conditions at the cap, even if the first one fails.
    if final || isempty(num_iters) || ok
        [gibbsOK,gibbs,u] = gibbs_condition(w,p,A,pprior,tol);
        passed = ok && gibbsOK;
    else
        passed = false;
    end
    stop = passed || final;
end
