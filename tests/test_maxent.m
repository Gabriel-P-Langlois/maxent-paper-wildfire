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

function testPathColumns(testCase)
groups = {'first','second'; [1 3],2};
w = [0 0 0; 0 0 0; 0 -1 -2];
verifyEqual(testCase,identify_group_thresholds(w,[1 0.9 0.8],groups),[2; 0]);
mask = logical([0 1; 1 0]);
p = [0.4 0.5; 0.6 0.5];
verifyEqual(testCase,reshape_probability(p,mask,2), ...
    [p(1,:); NaN NaN; NaN NaN; p(2,:)]);
end
