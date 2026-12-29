function verify_wildfire_benchmarks(out)
%VERIFY_WILDFIRE_BENCHMARKS Check the saved settings, stops, times and log.
T = readtable(fullfile(out,'timings.csv'),'TextType','string');
[model,method] = MaxentSettings.benchmarks();
grid = MaxentSettings.grid;
n = numel(grid);
runs = 1:MaxentSettings.repetitions;
raw = zeros(numel(model),numel(runs));
assert(numel(dir(fullfile(out,'*.mat')))==numel(raw));
assert(isequal(string(T.Properties.VariableNames),["model","method","run"+string(runs),"meanSeconds"]));
assert(isequal(T.model,model) && isequal(T.method,method));
for k = 1:numel(model)
    for j = runs
        v = load(fullfile(out,sprintf('run%d_%s_%s.mat',j,T.model(k),T.method(k))),'info');
        u = v.info;
        assert(u.valid && strcmp(u.name,T.model(k)) && strcmp(u.method,T.method(k)));
        assert(u.repeat==j && u.seed==1+numel(model)*(j-1)+k);
        assert(isequal(u.reg_path,grid) && u.max_iters==MaxentSettings.maxIters && u.tol==MaxentSettings.tol);
        assert(u.screening==MaxentSettings.screening);
        assert(u.npdhgRestart==(MaxentSettings.npdhgRestart && method(k)=="npdhg"));
        assert(u.fistaRestart==(MaxentSettings.fistaRestart && method(k)=="fista"));
        assert(isequal(size(u.iterations),[1 n]) && u.iterations(1)==0);
        assert(all(u.iterations>=0 & u.iterations<=u.max_iters & u.iterations==fix(u.iterations)));
        assert(isequal(u.atLimit,u.iterations==u.max_iters));
        assert(isequal(size(u.reason),[1 n]) && u.reason(1)=="initial_pair");
        converged = u.reason(2:end)=="solver_test";
        assert(all(converged | (u.atLimit(2:end) & u.reason(2:end)=="iteration_limit_reached")));
        A = u.accuracy;
        assert(isequal(size(A.gibbs),[1 n]) && isequal(size(A.subgradient),[1 n]));
        assert(all(isfinite(A.gibbs) & A.gibbs>=0 & isfinite(A.subgradient) & A.subgradient>=0));
        assert(all(isfinite(A.objective)) && all(A.massError>=0 & A.massError<=MaxentSettings.massTol));
        assert(isequal(A.passed,A.gibbs<=u.tol & A.subgradient<=u.tol));
        assert(u.passed==(all(converged) && all(A.passed)));
        assert(numel(u.seconds)==n && u.seconds(1)==0 && all(u.seconds(2:end)>0));
        assert(isfinite(u.screeningSetupSeconds) && u.screeningSetupSeconds>=0);
        if T.method(k)=="cdescent"
            assert(u.setupSeconds==u.screeningSetupSeconds);
        else
            assert(u.setupSeconds>u.screeningSetupSeconds);
        end
        raw(k,j) = u.setupSeconds + sum(u.seconds);
        assert(isfinite(raw(k,j)) && raw(k,j)==u.totalSeconds);
    end
end
expected = [raw sum(raw,2)/numel(runs)];
delta = abs(expected-T{:,3:end});
assert(all(delta<=1e-12*max(1,abs(expected)),'all'));
log = fileread(fullfile(out,'run.log'));
assert(count(log,'START run ')==numel(raw) && ~contains(log,'FAILED'));
fprintf('Verified %d paths, %d solver stops and %d means. Maximum CSV differences in seconds: runs %.17g, means %.17g.\n', ...
    numel(raw),numel(raw)*(n-1),numel(model),max(delta(:,runs),[],'all'),max(delta(:,end)));
end
