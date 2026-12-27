function ok = gibbs_condition(w,p,A,pprior,tol)
%GIBBS_CONDITION Check the L1 error at the returned coefficients.
%   A is n-by-m, w is m-by-1, and p and pprior are n-by-1.
    u = A*w;
    q = pprior.*exp(u-max(u));
    ok = norm(p-q/sum(q),1) <= tol;
end
