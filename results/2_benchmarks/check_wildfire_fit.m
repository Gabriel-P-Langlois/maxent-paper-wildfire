function [info,history] = check_wildfire_fit(D,fit,history)
%CHECK_WILDFIRE_FIT Check a completed path and compare it with prior methods.
%   Start with empty history for each model and repetition. Keep probability
%   vectors only until the last comparison. All checks use the full matrix.
info = rmfield(fit,{'p','w'});
n = numel(fit.lambda);
A.objective = zeros(1,n);
A.gibbs = zeros(1,n);
A.subgradient = zeros(1,n);
A.massError = abs(sum(fit.p,1)-1);
A.selected = fit.w~=0;
if strcmp(fit.name,'nogl')
    A.selected = false(size(D.groups,2),n);
    for g = 1:size(D.groups,2)
        A.selected(g,:) = any(fit.w(D.groups{2,g},:)~=0,1);
    end
end
logPrior = log(D.prior);
for i = 1:n
    w = fit.w(:,i);
    p = fit.p(:,i);
    t = fit.lambda(i);
    x = logPrior + D.X*w;
    shift = max(x);
    q = exp(x-shift);
    Z = sum(q);
    A.gibbs(i) = norm(q/Z-p,1);
    r = D.Ed - D.X.'*p;
    [H,A.subgradient(i)] = penaltyCheck(D,fit.name,w,r,t);
    A.objective(i) = dot(D.Ed,w)-t*H-shift-log(Z);
end
valid = all(isfinite(fit.w),1) & all(isfinite(fit.p) & fit.p>=0,1) & ...
    A.massError<=MaxentSettings.massTol & isfinite(A.objective) & ...
    isfinite(A.gibbs) & isfinite(A.subgradient) & isfinite(fit.lambda) & fit.lambda>0;
A.passed = valid & A.gibbs<=fit.tol & A.subgradient<=fit.tol;
info.accuracy = A;
% A finite, completed path has a time even when a residual exceeds tol.
info.valid = all(valid) && isfinite(fit.setupSeconds) && fit.setupSeconds>=0 && ...
    fit.seconds(1)==0 && all(fit.seconds(2:end)>0) && isfinite(fit.totalSeconds) && ...
    fit.totalSeconds==fit.setupSeconds+sum(fit.seconds);
info.passed = info.valid && all(fit.reason(2:end)=="solver_test") && all(A.passed);
info.comparisons = struct;
if isempty(history), history = {}; end
for j = 1:numel(history)
    prev = history{j};
    assert(strcmp(prev.name,fit.name) && isequal(prev.lambda,fit.lambda), ...
        'Cannot compare different models or regularization parameters.');
    C.objectiveDifference = abs(A.objective-prev.objective);
    C.probabilityL1 = sum(abs(fit.p-prev.p),1);
    C.differentSelection = xor(A.selected,prev.selected);
    info.comparisons.(prev.method) = C;
end
history{end+1} = struct('name',fit.name,'method',fit.method,'lambda',fit.lambda, ...
    'p',fit.p,'objective',A.objective,'selected',A.selected);
end

function [H,err] = penaltyCheck(D,name,w,r,t)
% Measure the distance to the scaled subdifferential independently of
% the stopping routines. For the infinity norm use the two dual conditions.
switch name
    case 'nogl'
        H = 0;
        err = 0;
        for g = 1:size(D.groups,2)
            I = D.groups{2,g};
            weight = sqrt(numel(I));
            u = norm(w(I));
            H = H + weight*u;
            scale = t*weight;
            if u==0
                e = norm(r(I))-scale;
            else
                e = norm(r(I)-scale*w(I)/u);
            end
            err = max(err,e/scale);
        end
    case 'linf'
        H = norm(w,inf);
        err = max(0,norm(r,1)-t)/t;
        if H>0
            err = max(err,abs(dot(w,r)-t*H)/(t*H));
        end
    otherwise
        a = str2double(extractAfter(name,'='));
        H = a*norm(w,1)+(1-a)*dot(w,w)/2;
        b = r-t*(1-a)*w;
        if a==0
            err = norm(b,inf)/t;
        else
            e = abs(b)-t*a;
            active = w~=0;
            e(active) = abs(b(active)-t*a*sign(w(active)));
            err = max([0;e])/(t*a);
        end
end
end
