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
verifyLessThan(testCase,n,500);
predicted = [0.4; 0.6].*exp(w);
verifyEqual(testCase,p,predicted/sum(predicted),'AbsTol',1e-12);
verifyEqual(testCase,p + 0.15*sign(w) + 0.85*w, ...
    [0.65; 0.35] + 0.85*wStar,'AbsTol',1e-12);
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
groups = {'first','second'; 1,2};
d = [1; 0];
verifyFalse(testCase,convergence_criterion_inf(39,500,1,d,0));
verifyTrue(testCase,convergence_criterion_inf(40,500,1,d,0));
verifyFalse(testCase,convergence_criterion_nogl(40,500,1,groups,2*d,0));
verifyTrue(testCase,convergence_criterion_nogl(500,500,1,groups,2*d,0));
verifyFalse(testCase,convergence_criterion_en(40,500,1,0.5,d,d,0));
end

function testSubgradientConditions(testCase)
% Constant scores keep the Gibbs probabilities fixed while w changes.
A = zeros(2,3);
p = [0.25;0.75];
w = [1;-1;0];
tol = 1e-5;
groups = {'first','second';[1 2],3};
en = @(d) convergence_criterion_en(40,500,1,0.5,w,d,tol,p,A,p);
gl = @(d) convergence_criterion_nogl(40,500,1,groups,d,tol,w,p,A,p);
linf = @(d) convergence_criterion_inf(40,500,1,d,tol,w,p,A,p);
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
verifyTrue(testCase,convergence_criterion_en(40,500,1,0,w,-w,tol,p,A,p));
end

function testGibbsCondition(testCase)
prior = [0.25;0.75];
p = prior + [6e-6;-6e-6];
A = eye(2);
w = zeros(2,1);
groups = {'first','second';1,2};
tol = 1e-5;
% Each probability error is below tol, but the L1 error exceeds tol.
verifyFalse(testCase,convergence_criterion_en(40,500,1,0.5,w,w,tol,p,A,prior));
verifyFalse(testCase,convergence_criterion_nogl(40,500,1,groups,w,tol,w,p,A,prior));
verifyFalse(testCase,convergence_criterion_inf(40,500,1,w,tol,w,p,A,prior));
verifyFalse(testCase,convergence_criterion_inf(39,500,1,w,tol,w,prior,A,prior));
verifyTrue(testCase,convergence_criterion_inf(40,500,1,w,tol,w,prior,A,prior));
verifyTrue(testCase,convergence_criterion_inf(500,500,1,w,tol,w,p,A,prior));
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

function testWarmStartsAndStops(testCase)
D.X = eye(2);
D.Ed = [0.5;0.5];
D.prior = [0.4;0.6];
D.groups = {'first','second';1,2};
fit = fit_wildfire_path(D,[1 0.99 0.98],1,'npdhg',@step);
verifyEqual(testCase,fit.w,[0 1 2;0 -1 -2]);
verifyEqual(testCase,fit.p,[0.4 0.6 0.4;0.6 0.4 0.6]);
verifyEqual(testCase,fit.iterations,[0 40 40000]);
verifyEqual(testCase,fit.reason,["initial_pair" "solver_test" "iteration_limit_reached"]);

    function [w,p,n] = step(w0,p0,~,~,cap,~)
        w = w0 + [1;-1];
        p = flipud(p0);
        if w0(1)==0
            n = 40;
        else
            n = cap;
        end
    end
end
