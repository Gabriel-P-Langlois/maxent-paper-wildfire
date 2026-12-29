function [w,p,n,restarts,reason,gibbs] = solve_maxent(S,D,L,w0,p0,t,max_iters,tol,u0)
%SOLVE_MAXENT Choose the solver and step sizes for one warm start.
%   D holds the full or reduced arrays. L is the path bound except
%   for signed aggregation, which uses the reduced bound.
    if nargin < 9, u0 = []; end
    A = D.X;
    Ed = D.Ed;
    prior = D.prior;
    switch S.model
        case 'en'
            a = S.alpha;
            switch S.method
                case 'npdhg'
                    if a > MaxentSettings.linearAlphaMax
                        [w,p,n,restarts,reason,gibbs] = npdhg_solver_en_sublinear(w0,prior,t,a,A, ...
                            2,0.5/L,0,Ed,max_iters,tol,S.npdhgRestart,L);
                    else
                        mu = (1-a)*t*0.5/L;
                        theta = 1-mu*(sqrt(1+2/mu)-1);
                        tau = (1-theta)/theta;
                        sigma = (1-theta)/(theta*(1-a)*t);
                        [w,p,n,restarts,reason,gibbs] = npdhg_solver_en_linear(w0,prior,t,a,A, ...
                            tau,sigma,theta,Ed,max_iters,tol,S.npdhgRestart,L);
                    end
                case 'fista'
                    tau = 1/L;
                    mu = (1-a)*t;
                    q = tau*mu/(1+tau*mu);
                    [w,p,n,restarts,reason,gibbs] = fista_solver_en(w0,prior,t,a,A,tau,mu,q,Ed,max_iters,tol);
                case 'cdescent'
                    restarts = 0;
                    [w,p,n,reason,gibbs] = cdescent_solver_en(w0,p0,t,a,A,Ed,max_iters,tol,prior,u0);
            end
        case 'nogl'
            if strcmp(S.method,'npdhg')
                [w,p,n,restarts,reason,gibbs] = npdhg_solver_nogl(w0,prior,t,D.groups,A, ...
                    2,0.5/L,0,Ed,max_iters,tol,S.npdhgRestart,L);
            else
                [w,p,n,restarts,reason,gibbs] = fista_solver_nogl(w0,prior,t,D.groups,A, ...
                    1/L,0,0,Ed,max_iters,tol);
            end
        case 'inf'
            if strcmp(S.method,'npdhg')
                [w,p,n,restarts,reason,gibbs] = npdhg_solver_inf(w0,prior,t,A,2,0.5/L,0,Ed,max_iters,tol,S.npdhgRestart,L);
            else
                [w,p,n,restarts,reason,gibbs] = fista_solver_inf(w0,prior,t,A,1/L,0,0,Ed,max_iters,tol);
            end
    end
end
