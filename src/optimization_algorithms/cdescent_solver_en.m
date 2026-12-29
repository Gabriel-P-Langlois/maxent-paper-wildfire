function [w_out,p_out,num_iters,reason,gibbs] = cdescent_solver_en(w_in,p_in,...
    t,alpha,A,Ed,max_iters,tol,pprior,u_in)
%CDESCENT_SOLVER_EN Fit the elastic net model by coordinate descent.
%   A is n-by-m with row j equal to Phi(j) transposed. Ed is the
%   m-by-1 empirical feature mean. w_in is the m-by-1 initial dual
%   vector. t > 0 is the regularization parameter.
%   p_in is the n-by-1 probability vector at w_in. pprior is the fixed
%   n-by-1 prior. At w_in = 0, p_in is the prior and pprior may be omitted.
%   With a fixed pprior, pass [] for p_in to rebuild it from w_in.
%   Optional u_in is A*w_in from a preceding full verification.
%   alpha is the elastic net mixing parameter in [0,1].
%   max_iters caps the iteration count. From iteration 40, tol bounds
%   both the scaled subgradient error and the Gibbs L1 error.
%   w_out is the final m-by-1 coefficient vector. p_out is the n-by-1
%   probability vector at the final coefficients.
%   num_iters counts completed iterations.
%   gibbs is the normalized Gibbs law at w_out from the final check.
%   reason is "solver_test" on success, including at max_iters, or
%   "iteration_limit_reached" if the final pair fails the tests.

% Auxiliary variables -- For the algorithm
if nargin < 9
    assert(all(w_in==0),'A nonzero warm start requires the fixed prior as the ninth argument.');
    pprior = p_in;
end
if nargin < 10 || isempty(u_in)
    tmp2 = A*w_in;
else
    tmp2 = u_in;
end
if isempty(p_in)
    p_in = pprior.*exp(tmp2-max(tmp2));
    p_in = p_in/sum(p_in);
end
tmp1 = ((p_in'*A)') - Ed;
wplus = w_in;

% Main algorithm
num_iters = 0; 
stop = false;
d = zeros(length(w_in),1);

% In the following, we need to compute estimate the stepsize of the 
% coordinate descent algorithm. This stepsize is derived from the analysis
% on pages 305-306 of Mohri et al. (2019) ML textbook.

while ~stop
    % Update counter
    num_iters = num_iters + 1;
    
    % Gradient of the smooth term of the object function
    tmp3 = tmp1 + (1-alpha)*t*w_in;

    % Compute descent directions
    for i=1:1:length(w_in)
       if(w_in(i)~=0)
           d(i) = (alpha*t)*sign(w_in(i)) + tmp3(i);
       elseif(abs(tmp3(i)) <= (alpha*t))
           d(i) = 0;
       else
           d(i) = -(alpha*t)*sign(w_in(i)) + tmp3(i);
       end
    end
    [~,j_ind] = max(abs(d));
    
    % Approximate steepest descent
    step_cond = w_in(j_ind) - tmp1(j_ind);

    if(abs(step_cond) <= (alpha*t))
        eta = -w_in(j_ind);
    elseif(step_cond > (alpha*t))
        eta = -((alpha*t)+tmp3(j_ind))/(1+t*(1-alpha));
    else
        eta = ((alpha*t)-tmp3(j_ind))/(1+t*(1-alpha));
    end
    
    % Update dual variable + scalar product
    wplus(j_ind) = w_in(j_ind) + eta;
    tmp2 = tmp2 + eta*A(:,j_ind);

    % Update the probability and the difference in expectations
    pplus = pprior.*exp(tmp2-max(tmp2));
    pplus = pplus/sum(pplus);
    tmp1 = (pplus.'*A).' - Ed;
    
    % Increment dual variable
    w_in = wplus;

    % Check both optimality conditions at (wplus,pplus).
    [stop,passed,gibbs] = convergence_criterion_en(num_iters,...
            max_iters,t,alpha,wplus,tmp1,tol,pplus,A,pprior);
end

% Final solutions
reason = "solver_test";
if ~passed, reason = "iteration_limit_reached"; end
p_out = pplus;
w_out = wplus;
end