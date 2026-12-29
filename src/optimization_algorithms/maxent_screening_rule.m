function mark = maxent_screening_rule(S,w,tPrev,t)
%MAXENT_SCREENING_RULE Select a reduction for 0 < t <= tPrev.
%   Zero leaves a feature free. For elastic net and non-overlapping
%   group lasso, one marks a zero coefficient. For the infinity norm,
%   +1 and -1 are the signs of saturated coefficients.
    validateattributes(tPrev,{'double'},{'scalar','real','positive','finite'});
    validateattributes(t,{'double'},{'scalar','real','positive','<=',tPrev});
    D = S.full;
    mark = zeros(size(D.Ed));
    if strcmp(S.model,'en') && S.alpha == 0
        return
    end

    % Reuse the full Gibbs check at exactly these coefficients. The
    % solver's primal iterate can differ from the Gibbs law at w.
    if ~isempty(S.gibbsP) && isequal(w,S.gibbsW)
        p = S.gibbsP;
    elseif ~any(w)
        p = D.prior/sum(D.prior);
    else
        u = D.X*w;
        p = D.prior.*exp(u-max(u));
        p = p/sum(p);
    end
    if any(~isfinite(p) | p <= 0)
        return
    end
    v = D.Ed - (p.'*D.X).';
    b = abs(v);
    R = S.R;
    margin = S.margin;
    conjugate = 0;
    switch S.model
        case 'en'
            a = S.alpha;
            threshold = t*a;
            penalty = threshold*norm(w,1) + t*(1-a)*dot(w,w)/2;
            if a < 1
                eta = t/tPrev;
                % Upper estimate of t H*(eta v/t), including roundoff.
                excess = max(eta*(b+margin)-threshold,0);
                conjugate = dot(excess,excess)/(2*t*(1-a));
            else
                eta = t/max(t,max(b+margin));
            end
        case 'nogl'
            R = S.groupR;
            margin = S.groupMargin;
            threshold = t*S.weight;
            b = zeros(size(R));
            penalty = 0;
            for g = 1:numel(R)
                I = D.groups{2,g};
                b(g) = norm(v(I));
                penalty = penalty + threshold(g)*norm(w(I));
            end
            eta = t/max(t,max((b+margin)./S.weight));
        case 'inf'
            eta = t/max(t,sum(b+margin));
            penalty = t*norm(w,inf);
    end

    % Full gap for an inexact preceding solve. Inflate the gap and use
    % the smaller discrepancy in the subtracted term of the radius.
    q = eta*p + (1-eta)*S.empirical;
    if any(q <= 0) || ~isfinite(eta)
        return
    end
    kl = dot(q,log(q)-log(p));
    pairing = eta*dot(w,v);
    slack = penalty + conjugate - pairing;
    guard = S.guard*(1+abs(kl)+penalty+conjugate+abs(pairing));
    gap = max(0,kl) + max(0,slack) + guard + eta*dot(abs(w),S.margin);
    if ~isfinite(gap)
        return
    end
    lower = max(b-margin,0);
    radius2 = (R+margin).^2*gap - (((1-eta)/2)*lower).^2;
    valid = isfinite(radius2) & radius2 >= 0;
    radius = sqrt(max(radius2,0));
    if strcmp(S.model,'inf')
        saturated = valid & ((1+eta)/2)*lower > radius+margin;
        mark(saturated) = sign(v(saturated));
    else
        upper = ((1+eta)/2)*(b+margin) + radius;
        remove = valid & upper+margin < threshold;
        if strcmp(S.model,'nogl')
            for g = find(remove).'
                mark(D.groups{2,g}) = 1;
            end
        else
            mark(remove) = 1;
        end
    end
end
