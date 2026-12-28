function fit = fit_wildfire_path(D,reg_path,lambda_est,method,solve)
%FIT_WILDFIRE_PATH Run a model's solver along the normalized grid reg_path.
%   The drivers supply the starting parameter lambda_est and a function
%   solve for one warm start. Column 1 contains zero coefficients and
%   the prior. Each later column uses the preceding solution.
%   fit.w and fit.p have one row per feature and retained cell-month,
%   respectively. fit.lambda, fit.iterations and fit.seconds are row
%   vectors with one entry per column. fit.setupSeconds times the norm
%   computation. fit.totalSeconds adds it once to the sum of the solve
%   times, which include per-solve stepsize setup. fit.reason distinguishes the
%   initial pair, a solver test and the iteration limit.

tol = 1e-5;
max_iters = 40000;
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
fit.seconds = zeros(1,n);
fit.reason = strings(1,n);
fit.reason(1) = "initial_pair";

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

for i = 2:n
    timer = tic;
    [w(:,i),p(:,i),fit.iterations(i)] = solve(w(:,i-1),p(:,i-1), ...
        fit.lambda(i),L,max_iters,tol);
    fit.seconds(i) = toc(timer);
    if fit.iterations(i) >= max_iters
        fit.reason(i) = "iteration_limit_reached";
    else
        fit.reason(i) = "solver_test";
    end
    fprintf('%d/%d, normalized %.4g, lambda %.8g, %d iterations, %s, %.6g seconds.\n', ...
        i,n,reg_path(i),fit.lambda(i),fit.iterations(i),fit.reason(i),fit.seconds(i));
end
fit.totalSeconds = fit.setupSeconds + sum(fit.seconds);
fprintf('Path time for %s = %.6g seconds including %.6g seconds of norm setup.\n', ...
    method,fit.totalSeconds,fit.setupSeconds);
fit.w = w;
fit.p = p;
fit.groupEntry = identify_group_thresholds(w,fit.lambda,D.groups);
end
