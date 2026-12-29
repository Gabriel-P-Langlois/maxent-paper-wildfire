function S = prepare_maxent_screening(D,empirical,penalty,method,L)
%PREPARE_MAXENT_SCREENING Prepare one path for solve_screened_maxent.
%   D contains X (states by features), prior and Ed (column vectors).
%   empirical is the distribution used to form Ed, output nine of
%   prepare_wildfire_data. Supply alpha in [0,1], 'nogl' (with D.groups)
%   or 'inf' as penalty. Use the same method and full stepsize bound L
%   as fit_wildfire_path, including L = [] for coordinate descent.
    [n,m] = size(D.X);
    S.method = validatestring(method,{'npdhg','fista','cdescent'});
    if isnumeric(penalty)
        validateattributes(penalty,{'double'},{'scalar','real','>=',0,'<=',1});
        S.model = 'en';
        S.alpha = penalty;
    else
        S.model = validatestring(penalty,{'nogl','inf'});
        assert(~strcmp(S.method,'cdescent'),'Coordinate descent requires the elastic net model.');
    end
    if ~strcmp(S.method,'cdescent')
        validateattributes(L,{'double'},{'real','scalar','finite','positive'});
    end
    S.full = D;
    S.L = L;
    S.last = [];
    S.gibbsW = [];
    S.gibbsP = [];
    if strcmp(S.model,'en') && S.alpha == 0
        return
    end

    validateattributes(D.X,{'double'},{'real','finite','nonempty','2d'});
    validateattributes(D.Ed,{'double'},{'real','finite','size',[m 1]});
    validateattributes(D.prior,{'double'},{'real','finite','positive','size',[n 1]});
    validateattributes(empirical,{'double'},{'real','finite','nonnegative','size',[n 1]});
    S.empirical = empirical;
    lo = min(D.X,[],1).';
    hi = max(D.X,[],1).';
    S.R = (hi-lo)/2;
    % Allow for rounding in sums over states and features.
    S.guard = 8*eps*max(n,m);
    S.margin = S.guard*max(1,max(abs(lo),abs(hi)));
    assert(abs(sum(empirical)-1) <= S.guard && abs(sum(D.prior)-1) <= S.guard, ...
        'Expected probability distributions for the prior and empirical data.');
    assert(all(abs(D.Ed-D.X.'*empirical) <= S.margin), ...
        'Ed must be the feature mean under the empirical distribution.');

    if strcmp(S.model,'nogl')
        groups = D.groups;
        G = size(groups,2);
        indices = cellfun(@(I) I(:),groups(2,:),'UniformOutput',false);
        assert(size(groups,1) == 2 && isequal(sort(vertcat(indices{:})),(1:m).'), ...
            'The groups must partition the feature indices.');
        S.weight = zeros(G,1);
        S.groupR = zeros(G,1);
        S.groupMargin = zeros(G,1);
        for g = 1:G
            I = groups{2,g};
            assert(~isempty(I),'Empty group.');
            S.weight(g) = sqrt(numel(I));
            S.groupR(g) = norm(S.R(I));
            S.groupMargin(g) = norm(S.margin(I));
        end
    end
end
