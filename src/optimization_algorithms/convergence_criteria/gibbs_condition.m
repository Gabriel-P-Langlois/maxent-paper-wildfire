function [ok,q,u] = gibbs_condition(w,p,A,pprior,tol)
%GIBBS_CONDITION Check the L1 error at the returned coefficients.
%   A is n-by-m, w is m-by-1, and p and pprior are n-by-1.
%   Return the normalized law and A*w for reuse after verification.
    if any(w)
        u = A*w;
        q = pprior.*exp(u-max(u));
    else
        % An empty active set fixes the predictor at zero.
        if nargout>2, u = zeros(size(pprior)); end
        q = pprior;
    end
    q = q/sum(q);
    ok = norm(p-q,1) <= tol;
end
