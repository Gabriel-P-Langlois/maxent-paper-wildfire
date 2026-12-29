function fit = fit_wildfire_path(D,reg_path,lambda_est,method,solve,screening,penalty,npdhgRestart)
%FIT_WILDFIRE_PATH Run a model's solver along the normalized grid reg_path.
%   The drivers supply lambda_est and pass [] for solve to use solve_maxent.
%   A custom solve handles one warm start. Column 1 contains zero coefficients and
%   the prior. Each later column uses the preceding solution.
%   fit.w and fit.p have one row per feature and retained cell-month,
%   respectively. fit.lambda, fit.iterations and fit.seconds are row
%   vectors with one entry per column. fit.setupSeconds includes norm
%   and screening setup. fit.totalSeconds adds it once to the solve
%   times, which include screening, verification and any restoration.
%   With screening enabled, supply D.empirical and alpha, 'nogl' or 'inf'
%   as penalty. retainedDimension counts coefficients before restoration.
%   restorations counts full restarts per column. The initial pair uses
%   the full dimension and has no iterations. solve returns w, p, the
%   iteration and restart counts, and the solver's termination reason.
%   fit.restarts counts adaptive resets separately from restorations.
%   fit.atLimit marks every solve that used the full iteration budget.

if nargin < 6, screening = false; end
if nargin < 8, npdhgRestart = MaxentSettings.directNpdhgRestart; end
validateattributes(npdhgRestart,{'logical'},{'scalar'});
assert(~npdhgRestart || strcmp(method,'npdhg'),'npdhgRestart requires NPDHG.');
validateattributes(screening,{'logical'},{'scalar'});
if screening && isequal(penalty,0), screening = false; end
tol = MaxentSettings.tol;
max_iters = MaxentSettings.maxIters;
fit.method = char(method);
fit.reg_path = reg_path;
fit.tol = tol;
fit.max_iters = max_iters;
fit.lambda = lambda_est*reg_path;
fit.min_path = reg_path(end);
n = numel(reg_path);
w = zeros(numel(D.Ed),n);
p = zeros(numel(D.prior),n);
p(:,1) = D.prior;
fit.iterations = zeros(1,n);
fit.atLimit = false(1,n);
fit.seconds = zeros(1,n);
fit.reason = strings(1,n);
fit.reason(1) = "initial_pair";
fit.screening = screening;
fit.npdhgRestart = npdhgRestart;
fit.fistaRestart = MaxentSettings.fistaRestart && strcmp(method,'fista');
fit.restarts = zeros(1,n);
fit.retainedDimension = repmat(numel(D.Ed),1,n);
fit.restorations = zeros(1,n);
fit.screeningSetupSeconds = 0;

% Compute and time the stepsize norm once per path.
switch method
    case 'npdhg'
        timer = tic;
        L = max(sum((D.X.').^2));
        fit.setupSeconds = toc(timer);
    case 'fista'
        timer = tic;
        L = svds(D.X,1);
        fit.setupSeconds = toc(timer);
    case 'cdescent'
        L = [];
        fit.setupSeconds = 0;
    otherwise
        error('Unknown fitting method: %s',method);
end

if screening
    timer = tic;
    S = prepare_maxent_screening(D,D.empirical,penalty,method,L);
    fit.screeningSetupSeconds = toc(timer);
    fit.setupSeconds = fit.setupSeconds + fit.screeningSetupSeconds;
elseif isempty(solve)
    S.method = char(method);
    S.npdhgRestart = npdhgRestart;
    if isnumeric(penalty)
        S.model = 'en';
        S.alpha = penalty;
    else
        S.model = penalty;
    end
end

for i = 2:n
    timer = tic;
    if screening
        [w(:,i),p(:,i),fit.iterations(i),S,~,restored,dimension,fit.restarts(i),fit.reason(i)] = ...
            solve_screened_maxent(S,w(:,i-1),p(:,i-1),fit.lambda(i-1), ...
            fit.lambda(i),max_iters,tol,npdhgRestart);
        fit.retainedDimension(i) = dimension;
        fit.restorations(i) = restored;
    elseif isempty(solve)
        [w(:,i),p(:,i),fit.iterations(i),fit.restarts(i),fit.reason(i)] = ...
            solve_maxent(S,D,L,w(:,i-1),p(:,i-1),fit.lambda(i),max_iters,tol);
    else
        [w(:,i),p(:,i),fit.iterations(i),fit.restarts(i),fit.reason(i)] = ...
            solve(w(:,i-1),p(:,i-1), ...
            fit.lambda(i),L,max_iters,tol);
    end
    fit.seconds(i) = toc(timer);
    fit.atLimit(i) = fit.iterations(i)==max_iters;
    status = fit.reason(i);
    if fit.atLimit(i), status = status + " (cap reached)"; end
    fprintf('%d/%d, normalized %.4g, lambda %.8g, %d iterations, %s, %.6g seconds.\n', ...
        i,n,reg_path(i),fit.lambda(i),fit.iterations(i),status,fit.seconds(i));
end
fit.totalSeconds = fit.setupSeconds + sum(fit.seconds);
fprintf('Path time for %s = %.6g seconds including %.6g seconds of setup.\n', ...
    method,fit.totalSeconds,fit.setupSeconds);
fit.w = w;
fit.p = p;
fit.groupEntry = identify_group_thresholds(w,fit.lambda,D.groups);
end
