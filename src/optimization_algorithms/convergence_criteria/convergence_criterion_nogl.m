function [stop,passed,gibbs] = convergence_criterion_nogl(num_iters,max_iters,...
                t,groups,diff,tol,w,p,A,pprior)
%CONVERGENCE_CRITERION_NOGL Check the non-overlapping group lasso stopping rule.
%   diff is the m-by-1 difference A' * p - Ed. t > 0 is the regularization
%   parameter. groups is a 2-by-G cell array with names in row 1 and
%   disjoint feature index sets covering 1:m in row 2.
%   From iteration 40, check the scaled block bounds. With the returned
%   pair, also check active block directions and the Gibbs L1 error
%   against tol. All calls stop at max_iters.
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

    ok = true;
    for g = 1:size(groups,2)
        ind = groups{2,g};
        scale = t*sqrt(numel(ind));
        if nargin == 6
            ok = norm(diff(ind),2) <= scale*(1+tol);
        elseif any(w(ind) ~= 0)
            ok = norm(-diff(ind)/scale-w(ind)/norm(w(ind),2),2) <= tol;
        else
            ok = norm(diff(ind)/scale,2)-1 <= tol;
        end
        if ~ok
            break
        end
    end
    if nargin == 6
        passed = ok;
        stop = passed || final;
        return
    end
    % Evaluate both conditions at the cap, even if the first one fails.
    if final || isempty(num_iters) || ok
        [gibbsOK,gibbs] = gibbs_condition(w,p,A,pprior,tol);
        passed = ok && gibbsOK;
    else
        passed = false;
    end
    stop = passed || final;
end
