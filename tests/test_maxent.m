function tests = test_maxent
%TEST_MAXENT Check the example, proximal operators and path utilities.
tests = functiontests(localfunctions);
end

function testExample(testCase)
[w,p,n] = maxent_example;
wStar = log(1.5)/2*[1; -1];
verifyClass(testCase,w,'double');
verifyClass(testCase,p,'double');
verifyEqual(testCase,w,wStar,'AbsTol',1e-12);
verifyEqual(testCase,p,[0.5; 0.5],'AbsTol',1e-12);
verifyLessThan(testCase,n,MaxentSettings.maxIters);
predicted = [0.4; 0.6].*exp(w);
verifyEqual(testCase,p,predicted/sum(predicted),'AbsTol',1e-12);
verifyEqual(testCase,p + 0.15*sign(w) + 0.85*w, ...
    [0.65; 0.35] + 0.85*wStar,'AbsTol',1e-12);
end

function testFistaRestart(testCase)
tol = MaxentSettings.tightTol;
limit = MaxentSettings.maxIters;
% The optimum cancels the prior log odds for each penalty.
prior = [0.4;0.6];
wStar = log(1.5)/2*[1;-1];
pStar = [0.5;0.5];
t = 0.05;
args = {zeros(2,1),prior,t};
groups = {'one','two';1,2};
for model = ["en","nogl","linf"]
    switch model
        case "en"
            solver = @fista_solver_en;
            alpha = 0.95;
            mu = (1-alpha)*t;
            Ed = pStar + t*alpha*sign(wStar) + mu*wStar;
            inputs = [args,{alpha,eye(2),1,mu,mu/(1+mu),Ed}];
        case "nogl"
            solver = @fista_solver_nogl;
            inputs = [args,{groups,eye(2),1,0,0,pStar+t*sign(wStar)}];
        case "linf"
            solver = @fista_solver_inf;
            inputs = [args,{eye(2),1,0,0,pStar+t*sign(wStar)/2}];
    end
    [~,~,~,rOff] = solver(inputs{:},limit,tol,false);
    verifyEqual(testCase,rOff,0);
    [w0,p0,n0,r0] = solver(inputs{:},limit,tol);
    [w,p,n,r] = solver(inputs{:},limit,tol,true);
    verifyEqual(testCase,{w0,p0,n0,r0},{w,p,n,r});
    verifyGreaterThan(testCase,r,0);
    verifyGreaterThanOrEqual(testCase,n,MaxentSettings.firstCheck);
    verifyLessThan(testCase,n,limit);
    verifyEqual(testCase,w,wStar,'AbsTol',1e-7);
    verifyEqual(testCase,p,pStar,'AbsTol',1e-7);
end
end

function testCoordinateDescentPrior(testCase)
limit = MaxentSettings.maxIters;
first = MaxentSettings.firstCheck;
A = [1 0;0 0];
prior = [0.4;0.6];
tol = MaxentSettings.tightTol;
w0 = zeros(2,1);
[w,p,n] = cdescent_solver_en(w0,prior,1,0.95,A,A.'*prior,limit,tol);
verifyEqual(testCase,n,first);
verifyEqual(testCase,w,w0);
verifyEqual(testCase,p,prior);

% The optimum cancels the prior log odds. Start above it so that the
% norm bound holds while the active coordinate still misses equality.
wStar = [log(1.5);0];
w0 = [1;0];
p0 = prior.*exp(A*w0);
p0 = p0/sum(p0);
t = 0.1;
for alpha = [0.95 0.40]
    Ed = A.'*[0.5;0.5] + t*(alpha*sign(wStar)+(1-alpha)*wStar);
    [w,p,n] = cdescent_solver_en(w0,p0,t,alpha,A,Ed,limit,tol,prior);
    verifyGreaterThan(testCase,n,first);
    verifyLessThan(testCase,n,limit);
    q = prior.*exp(A*w);
    verifyEqual(testCase,p,q/sum(q),'AbsTol',1e-12);
    verifyGreaterThan(testCase,w(1),0);
    verifyEqual(testCase,w(2),0);
    r = Ed-A.'*p-t*(1-alpha)*w;
    verifyLessThanOrEqual(testCase,abs(r(1)-t*alpha),tol*t*alpha);
    verifyLessThanOrEqual(testCase,abs(r(2)),(1+tol)*t*alpha);
end
end

function testCoordinateDescentPath(testCase)
D.X = [1 0;0 0];
D.prior = [0.4;0.6];
D.empirical = [0.65;0.35];
D.Ed = D.X.'*D.empirical;
D.groups = {'first','second';1,2};
fit = script_maxent_en(D,[1 0.9 0.8],'cdescent',0.95);
verifyEqual(testCase,fit.reason,["initial_pair" "solver_test" "solver_test"]);
verifyGreaterThan(testCase,fit.p(1,2),D.prior(1));
q = D.prior.*exp(D.X*fit.w);
verifyEqual(testCase,fit.p,q./sum(q,1),'AbsTol',1e-12);
end

function testProximalOperators(testCase)
groups = {'first','second'; [1 2],3};
x = [3; -4; 1];
verifyEqual(testCase,proximal_operator_en(x,2,0.5),[1; -1.5; 0],'AbsTol',1e-14);
verifyEqual(testCase,proximal_operator_inf(x,3),[2; -2; 1],'AbsTol',1e-14);
verifyEqual(testCase,proximal_operator_nogl(x,1,groups), ...
    [(1-sqrt(2)/5)*x(1:2); 0],'AbsTol',1e-14);
end

function testStoppingRules(testCase)
limit = MaxentSettings.maxIters;
first = MaxentSettings.firstCheck;
groups = {'first','second'; 1,2};
d = [1; 0];
verifyFalse(testCase,convergence_criterion_inf(first-1,limit,1,d,0));
verifyTrue(testCase,convergence_criterion_inf(first,limit,1,d,0));
verifyFalse(testCase,convergence_criterion_nogl(first,limit,1,groups,2*d,0));
verifyTrue(testCase,convergence_criterion_nogl(limit,limit,1,groups,2*d,0));
verifyFalse(testCase,convergence_criterion_en(first,limit,1,0.5,d,d,0));
end

function testSubgradientConditions(testCase)
limit = MaxentSettings.maxIters;
first = MaxentSettings.firstCheck;
% Constant scores keep the Gibbs probabilities fixed while w changes.
A = zeros(2,3);
p = [0.25;0.75];
w = [1;-1;0];
tol = MaxentSettings.tol;
groups = {'first','second';[1 2],3};
en = @(d) convergence_criterion_en(first,limit,1,0.5,w,d,tol,p,A,p);
gl = @(d) convergence_criterion_nogl(first,limit,1,groups,d,tol,w,p,A,p);
linf = @(d) convergence_criterion_inf(first,limit,1,d,tol,w,p,A,p);
verifyTrue(testCase,en([-1;1;0.5]));
verifyTrue(testCase,gl([-1;1;1]));
verifyTrue(testCase,linf([-0.25;0.75;0]));
% Each satisfies the norm bound but fails on the active set.
verifyFalse(testCase,en([-0.5;1;0]));
verifyFalse(testCase,gl([-1;-1;0]));
verifyFalse(testCase,linf([0;0;1]));
% Violations on inactive coordinates, zero blocks and outside the L1 ball.
verifyFalse(testCase,en([-1;1;0.51]));
verifyFalse(testCase,gl([-1;1;1.01]));
verifyFalse(testCase,linf([-0.5;0.5;0.01]));
verifyTrue(testCase,convergence_criterion_en(first,limit,1,0,w,-w,tol,p,A,p));
end

function testGibbsCondition(testCase)
limit = MaxentSettings.maxIters;
first = MaxentSettings.firstCheck;
prior = [0.25;0.75];
tol = MaxentSettings.tol;
p = prior + [0.6;-0.6]*tol;
A = eye(2);
w = zeros(2,1);
groups = {'first','second';1,2};
% Each probability error is below tol, but the L1 error exceeds tol.
verifyFalse(testCase,convergence_criterion_en(first,limit,1,0.5,w,w,tol,p,A,prior));
verifyFalse(testCase,convergence_criterion_nogl(first,limit,1,groups,w,tol,w,p,A,prior));
verifyFalse(testCase,convergence_criterion_inf(first,limit,1,w,tol,w,p,A,prior));
verifyFalse(testCase,convergence_criterion_inf(first-1,limit,1,w,tol,w,prior,A,prior));
verifyTrue(testCase,convergence_criterion_inf(first,limit,1,w,tol,w,prior,A,prior));
verifyTrue(testCase,convergence_criterion_inf(limit,limit,1,w,tol,w,p,A,prior));
end

function testPathColumns(testCase)
groups = {'first','second'; [1 3],2};
w = [0 0 0; 0 0 0; 0 -1 -2];
verifyEqual(testCase,identify_group_thresholds(w,[1 0.9 0.8],groups),[2; 0]);
mask = logical([0 1; 1 0]);
p = [0.4 0.5; 0.6 0.5];
verifyEqual(testCase,reshape_probability(p,mask,2), ...
    [p(1,:); NaN NaN; NaN NaN; p(2,:)]);
end

function testSavedFitLayout(testCase)
folder = testCase.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture);
verifyEqual(testCase,wildfire_model_name("alpha=0.4"),'elastic_net_alpha_040');
verifyEqual(testCase,wildfire_model_name('nogl'),'group_lasso');
verifyEqual(testCase,benchmark_file(folder.Folder,2,'alpha=0.95','npdhg'), ...
    fullfile(folder.Folder,'run_02_elastic_net_alpha_095_npdhg.mat'));
fit.name = 'linf';
fit.lambda = [1 0.5];
fit.p = [0.5 0.4; 0.5 0.6];
fit.w = [0 1; 0 -1];
fit.groupEntry = [2; 2];
fit.atLimit = [false false];
out = save_wildfire_fit(folder.Folder,fit,false(2,1));
verifyEqual(testCase,out,fullfile(folder.Folder,'infinity_norm'));
check = load(fullfile(out,'coefficients.mat'));
verifyEqual(testCase,check.sol_w,fit.w);
check = load(fullfile(out,'probabilities.mat'));
verifyEqual(testCase,check.reshaped_sol_p,fit.p);
check = load(fullfile(out,'regularization_path.mat'));
verifyEqual(testCase,check.lambda,fit.lambda);
check = load(fullfile(out,'group_entries.mat'));
verifyEqual(testCase,check.ind_threshold_groups,fit.groupEntry);
check = load(fullfile(out,'run_info.mat'));
verifyEqual(testCase,check.info.name,fit.name);
end

function testPathTiming(testCase)
D.X = diag([2 1]);
D.prior = [0.4;0.6];
D.Ed = D.X.'*D.prior;
D.groups = {'first','second';1,2};
for method = ["npdhg","fista","cdescent"]
    fit = fit_wildfire_path(D,[1 0.99 0.98],1,method,@step);
    verifyEqual(testCase,fit.max_iters,MaxentSettings.maxIters);
    verifyFalse(testCase,any(fit.atLimit));
    verifyEqual(testCase,fit.seconds(1),0);
    verifyGreaterThanOrEqual(testCase,fit.seconds,zeros(1,3));
    if method=="cdescent"
        verifyEqual(testCase,fit.setupSeconds,0);
    else
        verifyGreaterThanOrEqual(testCase,fit.setupSeconds,0);
    end
    verifyEqual(testCase,fit.totalSeconds,fit.setupSeconds+sum(fit.seconds));
end

    function [w,p,n,restarts,reason] = step(w,p,~,L,~,~)
        restarts = 0; reason = "solver_test";
        switch method
            case "npdhg"
                verifyEqual(testCase,L,4);
            case "fista"
                verifyEqual(testCase,L,2,'AbsTol',1e-12);
            case "cdescent"
                verifyEmpty(testCase,L);
        end
        n = MaxentSettings.firstCheck;
    end
end

function testWarmStartsAndStops(testCase)
limit = MaxentSettings.maxIters;
D.X = eye(2);
D.Ed = [0.5;0.5];
D.prior = [0.4;0.6];
D.groups = {'first','second';1,2};
fit = fit_wildfire_path(D,[1 0.99 0.98],1,'npdhg',@step);
verifyEqual(testCase,fit.w,[0 1 2;0 -1 -2]);
verifyEqual(testCase,fit.p,[0.4 0.6 0.4;0.6 0.4 0.6]);
verifyEqual(testCase,fit.iterations,[0 limit limit]);
verifyEqual(testCase,fit.atLimit,[false true true]);
verifyEqual(testCase,fit.reason,["initial_pair" "solver_test" "iteration_limit_reached"]);

    function [w,p,n,restarts,reason] = step(w0,p0,~,~,cap,~)
        restarts = 0; n = cap;
        w = w0 + [1;-1];
        p = flipud(p0);
        if w0(1)==0
            reason = "solver_test";
        else
            reason = "iteration_limit_reached";
        end
    end
end

function testScreeningPath(testCase)
D.X = [1 0 0;0 0 0];
D.prior = [0.4;0.6];
D.empirical = [0.65;0.35];
D.Ed = D.X.'*D.empirical;
D.groups = {'first','second';[1 3],2};
grid = [1 0.99 0.98];
for a = [0 0.4 0.95 1]
    base = script_maxent_en(D,grid,'cdescent',a,false);
    fit = script_maxent_en(D,grid,'cdescent',a);
    verifyFalse(testCase,base.screening);
    verifyEqual(testCase,fit.screening,a~=0);
    verifyEqual(testCase,fit.retainedDimension,[3 1 1]+[0 2 2]*(a==0));
    verifyEqual(testCase,fit.restorations,[0 0 0]);
    verifyEqual(testCase,fit.w,base.w,'AbsTol',1e-10);
    verifyEqual(testCase,fit.p,base.p,'AbsTol',1e-10);
    verifyEqual(testCase,fit.totalSeconds,fit.setupSeconds+sum(fit.seconds));
    verifyEqual(testCase,fit.screeningSetupSeconds,fit.setupSeconds);
end
% A single noncontiguous group remains after screening.
fit = script_maxent_nogl(D,grid,'npdhg');
verifyTrue(testCase,fit.screening);
verifyTrue(testCase,fit.npdhgRestart);
verifyEqual(testCase,fit.retainedDimension,[3 2 2]);
verifyEqual(testCase,fit.reason(2:3),["solver_test" "solver_test"]);
verifyEqual(testCase,fit.groupEntry,[2;0]);
end

function testScreeningBoundsAndRestoration(testCase)
limit = MaxentSettings.maxIters;
tol = MaxentSettings.tol;
D.X = [1 0;0 0];
D.prior = [0.4;0.6];
e = [0.65;0.35];
D.Ed = D.X.'*e;
S = prepare_maxent_screening(D,e,1,'cdescent',[]);
w0 = zeros(2,1);
[w,p,n,S,ok,restored,d] = solve_screened_maxent(S,w0,D.prior,1,0.4,limit,tol);
verifyTrue(testCase,ok && ~restored);
verifyEqual(testCase,{w,p,n,d},{w0,D.prior,0,0});
% At the exact lasso threshold the first feature must remain available.
verifyEqual(testCase,maxent_screening_rule(S,w0,0.25,0.25),[0;1]);
F = D;
F.X = eye(2);
F.Ed = e;
full = prepare_maxent_screening(F,e,1,'cdescent',[]);
[~,~,~,~,ok,restored,d] = solve_screened_maxent(full,w0,F.prior,0.25,0.25,limit,tol);
verifyTrue(testCase,ok && ~restored && d==2);
[~,~,~,S,ok,restored,d] = solve_screened_maxent(S,w0,D.prior,0.25,0.24,limit,tol);
verifyTrue(testCase,ok && ~restored && d==1);
% Deliberately corrupt the retained mean. The reduced zero solution
% fails full verification. The two solves share one iteration budget.
S.last.Ed = 0.4;
shortLimit = MaxentSettings.firstCheck+1;
[~,~,n,~,ok,restored,~,~,reason] = solve_screened_maxent(S,w0,D.prior,0.25,0.24,shortLimit,tol);
verifyEqual(testCase,reason,"iteration_limit_reached");
verifyTrue(testCase,restored && ~ok);
verifyEqual(testCase,n,shortLimit);
[w,~,n,~,ok,restored] = solve_screened_maxent(S,w0,D.prior,0.25,0.24,limit,tol);
verifyTrue(testCase,restored && ok && w(1)>0 && n<limit);
end

function testSignedScreening(testCase)
D.X = eye(2);
D.prior = [0.4;0.6];
D.empirical = [0.525;0.475];
D.Ed = D.empirical;
D.groups = {'first','second';1,2};
S = prepare_maxent_screening(D,D.empirical,'inf','fista',1);
verifyEqual(testCase,maxent_screening_rule(S,zeros(2,1),0.25,0.249),[1;-1]);
for method = ["npdhg","fista"]
    fit = script_maxent_inf(D,[1 0.996],method);
    verifyTrue(testCase,fit.screening);
    verifyEqual(testCase,fit.npdhgRestart,method=="npdhg");
    verifyEqual(testCase,fit.retainedDimension,[2 1]);
    verifyEqual(testCase,fit.w(1,2),-fit.w(2,2),'AbsTol',1e-10);
    verifyEqual(testCase,fit.p(1,2),0.525-fit.lambda(2)/2,'AbsTol',MaxentSettings.tol);
    verifyEqual(testCase,fit.reason(2),"solver_test");
end
end

function testScreeningGibbsReuse(testCase)
tol = MaxentSettings.tightTol;
% A capped primal iterate can differ from the law at the returned w.
D.X = eye(2);
D.prior = [0.5;0.5];
D.Ed = [0.8;0.2];
D.groups = {'first','second';1,2};
for penalty = {0.4,0.95,'nogl','inf'}
    for method = ["npdhg","fista"]
        fresh = prepare_maxent_screening(D,D.Ed,penalty{1},method,1);
        [w,p,~,S,ok] = solve_screened_maxent(fresh,zeros(2,1),D.prior,0.3,0.1,1,tol);
        q = D.prior.*exp(w-max(w));
        q = q/sum(q);
        verifyFalse(testCase,ok);
        verifyGreaterThan(testCase,norm(p-q,1),1e-7);
        verifyEqual(testCase,S.gibbsW,w);
        verifyEqual(testCase,S.gibbsP,q);
        verifyEqual(testCase,maxent_screening_rule(S,w,0.1,0.09), ...
            maxent_screening_rule(fresh,w,0.1,0.09));
        other = -w;
        verifyEqual(testCase,maxent_screening_rule(S,other,0.1,0.09), ...
            maxent_screening_rule(fresh,other,0.1,0.09));
    end
end
end

function testScreenedCoordinateInitialization(testCase)
tol = MaxentSettings.tightTol;
limit = MaxentSettings.maxIters;
D.X = [1 0;0 0];
D.prior = [0.4;0.6];
e = [0.65;0.35];
D.Ed = D.X.'*e;
S = prepare_maxent_screening(D,e,1,'cdescent',[]);
% Project a nonzero coefficient out of the warm start.
w0 = [0.01;1e-4];
u = D.X*w0;
p0 = D.prior.*exp(u-max(u));
p0 = p0/sum(p0);
[w,p,n,S,ok,restored,d] = solve_screened_maxent(S,w0,p0,0.25,0.24,limit,tol);
verifyTrue(testCase,ok && ~restored && d==1);
[x,q,k] = cdescent_solver_en(w0(1),p0,0.24,1,D.X(:,1),D.Ed(1),limit,tol,D.prior);
verifyEqual(testCase,{w,p,n},{[x;0],q,k});
% Force restoration at a nonzero restricted solution.
S.last.Ed = 0.67;
[w,~,~,S,ok,restored] = solve_screened_maxent(S,w0,p0,0.25,0.24,limit,tol);
verifyTrue(testCase,ok && restored);
u = D.X*w;
q = D.prior.*exp(u-max(u));
verifyEqual(testCase,S.gibbsP,q/sum(q));
verifyEqual(testCase,S.gibbsW,w);
end

function testFinalIteration(testCase)
tightTol = MaxentSettings.tightTol;
limit = MaxentSettings.maxIters;
first = MaxentSettings.firstCheck;
tol = MaxentSettings.tol;
% Both checks pass on the first scheduled test. Perturb either one.
p = [0.5;0.5]; A = eye(2); w = zeros(2,1);
groups = {'first','second';1,2};
for cap = [1 first limit]
    for k = 1:3
        q = p; d = w;
        if k==2, q = p+[0.01;-0.01]; end
        if k==3, d(1) = 2; end
        [s1,c1] = convergence_criterion_en(cap,cap,1,1,w,d,tol,q,A,p);
        [s2,c2] = convergence_criterion_nogl(cap,cap,1,groups,d,tol,w,q,A,p);
        [s3,c3] = convergence_criterion_inf(cap,cap,1,d,tol,w,q,A,p);
        verifyTrue(testCase,s1 && s2 && s3);
        verifyEqual(testCase,[c1 c2 c3],repmat(k==1,1,3));
    end
end
% Find the first passing step of a nonstationary coordinate descent run.
D = [1 0;0 0]; prior = [0.4;0.6]; Ed = [0.65;0];
args = {w,prior,0.1,0.95,D,Ed};
[~,~,n] = cdescent_solver_en(args{:},limit,tightTol,prior);
verifyGreaterThan(testCase,n,first);
verifyLessThan(testCase,n,limit);
[~,~,count,reason] = cdescent_solver_en(args{:},n,tightTol,prior);
verifyEqual(testCase,{count,reason},{n,"solver_test"});
[~,~,count,reason] = cdescent_solver_en(args{:},n-1,tightTol,prior);
verifyEqual(testCase,{count,reason},{n-1,"iteration_limit_reached"});
end

function testSolverReasons(testCase)
A = eye(2); prior = [0.5;0.5]; w = zeros(2,1);
groups = {'first','second';1,2};
t = 0.1; a = 0.4; mu = t*(1-a);
theta = 1-mu/2*(sqrt(1+4/mu)-1);
tau = (1-theta)/theta;
for pass = [true false]
    Ed = prior;
    expected = "solver_test";
    if ~pass
        Ed = [0.9;0.1];
        expected = "iteration_limit_reached";
    end
    inputs = {w,prior,t};
    final = {Ed,1,MaxentSettings.tightTol};
    [~,~,~,~,r1] = npdhg_solver_en_linear(inputs{:},a,A,tau,tau/mu,theta,final{:},true);
    [~,~,~,~,r2] = npdhg_solver_en_sublinear(inputs{:},1,A,2,0.5,0,final{:},true);
    [~,~,~,~,r3] = npdhg_solver_nogl(inputs{:},groups,A,2,0.5,0,final{:},true);
    [~,~,~,~,r4] = npdhg_solver_inf(inputs{:},A,2,0.5,0,final{:},true);
    [~,~,~,~,r5] = fista_solver_en(inputs{:},1,A,1,0,0,final{:});
    [~,~,~,~,r6] = fista_solver_nogl(inputs{:},groups,A,1,0,0,final{:});
    [~,~,~,~,r7] = fista_solver_inf(inputs{:},A,1,0,0,final{:});
    [~,~,~,r8] = cdescent_solver_en(w,prior,t,1,A,final{:},prior);
    verifyEqual(testCase,[r1 r2 r3 r4 r5 r6 r7 r8],repmat(expected,1,8));
end
end

function testNpdHgRestart(testCase)
% The reference bound survives the reset. The first point of a new
% segment has no predecessor, even when the gradient norm is small.
[reset,last,b] = npdhg_restart(2,0,1,[],[]);
verifyFalse(testCase,reset);
[reset,last,b] = npdhg_restart(2,1,1,last,b);
verifyTrue(testCase,reset);
verifyEmpty(testCase,last);
verifyEqual(testCase,b,1);
[reset,last,b] = npdhg_restart(4,2,1,last,b);
verifyFalse(testCase,reset);
verifyEqual(testCase,b,1);
verifyFalse(testCase,npdhg_restart(3.75,3,1,last,b));
D.X = [eye(2) zeros(2,1)];
D.prior = [0.4;0.6];
D.empirical = [0.55;0.45];
D.Ed = D.X.'*D.empirical;
D.groups = {'first','second';[1 2],3};
for screening = [false true]
    fit = script_maxent_en(D,[1 0.9],'npdhg',0.95,screening);
    verifyTrue(testCase,fit.npdhgRestart);
    verifyEqual(testCase,fit.reason(2),"solver_test");
    verifyGreaterThan(testCase,fit.restarts(2),0);
    verifyEqual(testCase,fit.retainedDimension(2),3-double(screening));
end
fit = script_maxent_en(D,[1 0.9],'npdhg',0.95,true,false);
verifyFalse(testCase,fit.npdhgRestart);
verifyEqual(testCase,fit.restarts(2),0);
end

function testBenchmarkTiming(testCase)
folder = testCase.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture);
out = folder.Folder;
D.X = eye(2);
D.prior = [0.5;0.5];
D.Ed = D.prior;
[models,methods] = MaxentSettings.benchmarks();
model = models(1);
method = methods(1);
fit.name = char(model);
fit.method = char(method);
fit.lambda = [1 0.1];
fit.tol = MaxentSettings.tol;
fit.w = zeros(2,2);
fit.max_iters = MaxentSettings.maxIters;
fit.iterations = [0 fit.max_iters];
fit.atLimit = [false true];
fit.setupSeconds = 1;
runs = 1:MaxentSettings.repetitions;
for j = runs
    fit.seconds = [0 j];
    fit.totalSeconds = 1+j;
    fit.p = [D.prior D.prior];
    fit.reason = ["initial_pair" "solver_test"];
    if j==1
        fit.p(:,2) = [0.8;0.2];
        fit.reason(2) = "iteration_limit_reached";
    end
    info = check_wildfire_fit(D,fit,[]);
    verifyTrue(testCase,info.valid && info.atLimit(2));
    verifyEqual(testCase,info.passed,j~=1);
    verifyEqual(testCase,info.accuracy.gibbs(2)>fit.tol,j==1);
    verifyEqual(testCase,info.accuracy.subgradient(2)>fit.tol,j==1);
    file = benchmark_file(out,j,model,method);
    save(file,'info');
end
write_wildfire_timings(out,model,method);
T = readtable(fullfile(out,'timings.csv'),'TextType','string');
verifyEqual(testCase,[T.model T.method],[model method]);
verifyEqual(testCase,T{:,3:end-1},1+runs);
verifyEqual(testCase,T.meanSeconds,1+(1+numel(runs))/2);
delete(file);
verifyError(testCase,@() write_wildfire_timings(out,model,method),'maxent:IncompleteBenchmark');
fit.p(:,2) = [1.1;-0.1];
info = check_wildfire_fit(D,fit,[]);
verifyFalse(testCase,info.valid);
save(file,'info');
verifyError(testCase,@() write_wildfire_timings(out,model,method),'maxent:IncompleteBenchmark');
end
