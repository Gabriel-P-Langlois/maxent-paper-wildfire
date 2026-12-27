%%  Description
%   This function computes the proximal operator
%   of the non-overlapping group lasso penalty. That is, we compute
%
%   yprox = argmin_{y \in \Rn} (0.5/t)*norm(x-y)_{2}^{2} + 
%               \sum_{g=1}^{G} \sqrt{m_g} \normtwo_{2,g}{y}.
%
%   where x \in \Rm, t > 0, and m_{g} = # of elements in the group g.
%
% Note: The input groups consist of a cell structure containing the 
%       indices of the groups. The groups should form a partition 
%       of {1,...,m} and should not overlap.


%% Function
function yprox = proximal_operator_nogl(x,t,groups)
%PROXIMAL_OPERATOR_NOGL Apply the proximal operator of the non-overlapping group lasso.
%   For x of size m-by-1 and t > 0, yprox is the m-by-1 minimizer
%   of norm(x-y,2)^2/2 + t*H(y), where H sums sqrt(numel(I))*norm(y(I),2)
%   over the index sets I in groups.
%   groups is a 2-by-G cell array (G >= 2) with names in row 1 and
%   disjoint feature index sets covering 1:m in row 2.
    yprox = x;
    for i=1:1:length(groups)
        ind = groups{2,i};
        yprox(ind) = proximal_operator_l2(x(ind),sqrt(length(ind))*t);
    end
end