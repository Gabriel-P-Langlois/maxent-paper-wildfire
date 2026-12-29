function yprox = proximal_operator_inf(x,t)
%PROXIMAL_OPERATOR_INF Apply the proximal operator of the infinity norm.
%   For x of size m-by-1 and t > 0, yprox is the m-by-1 minimizer
%   of norm(x-y,2)^2/2 + t*H(y), where H(y) = norm(y,inf).
%   By Moreau's identity, subtract the projection onto the l1 ball
%   of radius t. See L. Condat, "Fast projection onto the simplex and
%   the l1 ball," Mathematical Programming 158 (2016), 575-585,
%   Proposition 2.1 and Algorithm 1.

magnitude = abs(x);
if sum(magnitude) <= t
    yprox = zeros(size(x));
    return
end

% Find the last sorted entry above its candidate simplex threshold.
u = sort(magnitude(:),'descend');
thresholds = (cumsum(u) - t) ./ (1:numel(u))';
k = find(u > thresholds,1,'last');
if isempty(k)
    % Subtracting a very small t can round back to the largest entry.
    yprox = x;
    return
end

% Subtracting the projection clips each magnitude at the threshold.
cutoff = max(0,thresholds(k));
yprox = sign(x) .* min(magnitude,cutoff);
end
