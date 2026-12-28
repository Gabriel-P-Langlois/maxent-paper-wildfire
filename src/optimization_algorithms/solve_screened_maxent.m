function [w,p,n,S,ok,restored,dimension,restarts,reason] = ...
    solve_screened_maxent(S,w0,p0,tPrev,t,max_iters,tol,npdhgRestart)
%SOLVE_SCREENED_MAXENT Solve one problem from the preceding full pair.
%   Initialize S with prepare_maxent_screening and pass the returned S
%   to the next call on this path. tPrev and t are unnormalized.
%   n counts iterations across both solves. ok indicates full optimality
%   within tol. restored indicates a restart on all columns.
%   dimension counts coefficients before any restoration.
%   Optional npdhgRestart defaults to false. restarts counts adaptive
%   resets across both solves. reason describes the full solution.
    if nargin < 8, npdhgRestart = false; end
    S.npdhgRestart = npdhgRestart;
    restarts = 0;
    validateattributes(max_iters,{'double'},{'scalar','positive','integer','finite'});
    mark = maxent_screening_rule(S,w0,tPrev,t);
    aggregate = strcmp(S.model,'inf');
    restored = false;
    dimension = numel(mark);
    if ~any(mark) || (aggregate && nnz(mark) == 1)
        % A single signed column gives no dimension reduction.
        S.last = [];
        [w,p,n,restarts,reason] = solve(S,S.full,S.L,w0,p0,t,max_iters,tol);
        ok = reason=="solver_test";
        return
    end

    if ~aggregate && all(mark)
        dimension = 0;
        S.last = [];
        w = zeros(size(w0));
        p = S.full.prior;
        n = 0;
    else
        if isempty(S.last) || ~isequal(S.last.mark,mark)
            S.last = reduce(S,mark);
        end
        B = S.last;
        dimension = size(B.X,2);
        I = B.free;
        x = w0(I);
        if aggregate
            % Orthogonal projection of w0 onto the signed subspace.
            x = [dot(mark,w0)/nnz(mark); x];
        elseif strcmp(S.method,'cdescent') && any(w0(mark ~= 0) ~= 0)
            p0 = gibbs_at(B,x);
        end
        [x,p,n,restarts] = solve(S,B,B.L,x,p0,t,max_iters,tol);
        if aggregate
            w = mark*x(1);
            w(I) = x(2:end);
        else
            w = zeros(size(w0));
            w(I) = x;
        end
    end

    ok = full_check(S,w,p,t,tol);
    if ok
        reason = "solver_test";
    elseif n >= max_iters
        reason = "iteration_limit_reached";
    else
        restored = true;
        S.last = [];
        if strcmp(S.method,'cdescent')
            p = gibbs_at(S.full,w);
        end
        [w,p,extra,resets,reason] = solve(S,S.full,S.L,w,p,t,max_iters-n,tol);
        restarts = restarts + resets;
        n = n + extra;
        ok = full_check(S,w,p,t,tol);
        if ok
            reason = "solver_test";
        elseif reason=="solver_test"
            reason = "verification_failed";
        end
    end
end

function B = reduce(S,mark)
% Build the working matrix once per change of indices or signs.
    D = S.full;
    B.mark = mark;
    I = find(mark == 0);
    B.free = I;
    B.prior = D.prior;
    if strcmp(S.model,'inf')
        B.X = [D.X*mark, D.X(:,I)];
        B.Ed = [dot(mark,D.Ed); D.Ed(I)];
        % Squared maximum row norm bounds the squared half diameter.
        B.L = max(sum(B.X.^2,2));
        return
    end
    B.L = S.L;
    B.X = D.X(:,I);
    B.Ed = D.Ed(I);
    if strcmp(S.model,'nogl')
        position = zeros(1,numel(mark));
        position(I) = 1:numel(I);
        keep = false(1,size(D.groups,2));
        for g = 1:numel(keep)
            keep(g) = mark(D.groups{2,g}(1)) == 0;
        end
        B.groups = D.groups(:,keep);
        for g = 1:size(B.groups,2)
            B.groups{2,g} = position(B.groups{2,g});
        end
    end
end

function p = gibbs_at(D,w)
    u = D.X*w;
    p = D.prior.*exp(u-max(u));
    p = p/sum(p);
end

function ok = full_check(S,w,p,t,tol)
% Use all discrepancies, including any cancellation in a signed sum.
    D = S.full;
    diff = (p.'*D.X).' - D.Ed;
    switch S.model
        case 'en'
            ok = convergence_criterion_en([],[],t,S.alpha,w,diff,tol,p,D.X,D.prior);
        case 'nogl'
            ok = convergence_criterion_nogl([],[],t,D.groups,diff,tol,w,p,D.X,D.prior);
        case 'inf'
            ok = convergence_criterion_inf([],[],t,diff,tol,w,p,D.X,D.prior);
    end
end

function [w,p,n,restarts,reason] = solve(S,D,L,w0,p0,t,max_iters,tol)
% The solvers receive the working arrays directly. L is the full
% path bound for zero screening and the reduced bound for aggregation.
    A = D.X;
    Ed = D.Ed;
    prior = D.prior;
    switch S.model
        case 'en'
            a = S.alpha;
            switch S.method
                case 'npdhg'
                    if a > 0.55
                        [w,p,n,restarts,reason] = npdhg_solver_en_sublinear(w0,prior,t,a,A, ...
                            2,0.5/L,0,Ed,max_iters,tol,S.npdhgRestart,L);
                    else
                        mu = (1-a)*t*0.5/L;
                        theta = 1-mu*(sqrt(1+2/mu)-1);
                        tau = (1-theta)/theta;
                        sigma = (1-theta)/(theta*(1-a)*t);
                        [w,p,n,restarts,reason] = npdhg_solver_en_linear(w0,prior,t,a,A, ...
                            tau,sigma,theta,Ed,max_iters,tol,S.npdhgRestart,L);
                    end
                case 'fista'
                    tau = 1/L;
                    mu = (1-a)*t;
                    q = tau*mu/(1+tau*mu);
                    [w,p,n,restarts,reason] = fista_solver_en(w0,prior,t,a,A,tau,mu,q,Ed,max_iters,tol);
                case 'cdescent'
                    restarts = 0;
                    [w,p,n,reason] = cdescent_solver_en(w0,p0,t,a,A,Ed,max_iters,tol,prior);
            end
        case 'nogl'
            if strcmp(S.method,'npdhg')
                [w,p,n,restarts,reason] = npdhg_solver_nogl(w0,prior,t,D.groups,A, ...
                    2,0.5/L,0,Ed,max_iters,tol,S.npdhgRestart,L);
            else
                [w,p,n,restarts,reason] = fista_solver_nogl(w0,prior,t,D.groups,A, ...
                    1/L,0,0,Ed,max_iters,tol);
            end
        case 'inf'
            if strcmp(S.method,'npdhg')
                [w,p,n,restarts,reason] = npdhg_solver_inf(w0,prior,t,A,2,0.5/L,0,Ed,max_iters,tol,S.npdhgRestart,L);
            else
                [w,p,n,restarts,reason] = fista_solver_inf(w0,prior,t,A,1/L,0,0,Ed,max_iters,tol);
            end
    end
end
