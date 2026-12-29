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
    if nargin < 8, npdhgRestart = MaxentSettings.directNpdhgRestart; end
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
        [w,p,n,restarts,reason,S.gibbsP] = solve_maxent(S,S.full,S.L,w0,p0,t,max_iters,tol);
        S.gibbsW = w;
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
            % Rebuild p0 from the solver's initial product on B.
            p0 = [];
        end
        [x,p,n,restarts] = solve_maxent(S,B,B.L,x,p0,t,max_iters,tol);
        if aggregate
            w = mark*x(1);
            w(I) = x(2:end);
        else
            w = zeros(size(w0));
            w(I) = x;
        end
    end

    [ok,S.gibbsP,u] = full_check(S,w,p,t,tol);
    if ok
        reason = "solver_test";
    elseif n >= max_iters
        reason = "iteration_limit_reached";
    else
        restored = true;
        S.last = [];
        % Coordinate descent starts from the checked law and product.
        % All full solvers check both conditions before they stop.
        [w,p,extra,resets,reason,S.gibbsP] = solve_maxent(S,S.full,S.L,w,S.gibbsP, ...
            t,max_iters-n,tol,u);
        restarts = restarts + resets;
        n = n + extra;
        ok = reason=="solver_test";
    end
    S.gibbsW = w;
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

function [ok,gibbs,u] = full_check(S,w,p,t,tol)
% Use all discrepancies, including any cancellation in a signed sum.
    D = S.full;
    u = [];
    diff = (p.'*D.X).' - D.Ed;
    switch S.model
        case 'en'
            [ok,~,gibbs,u] = convergence_criterion_en([],[],t,S.alpha,w,diff,tol,p,D.X,D.prior);
        case 'nogl'
            [ok,~,gibbs] = convergence_criterion_nogl([],[],t,D.groups,diff,tol,w,p,D.X,D.prior);
        case 'inf'
            [ok,~,gibbs] = convergence_criterion_inf([],[],t,diff,tol,w,p,D.X,D.prior);
    end
end
