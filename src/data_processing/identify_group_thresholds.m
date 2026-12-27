function ind_groups = identify_group_thresholds(sol_w,lambda,groups)
%IDENTIFY_GROUP_THRESHOLDS Find each group's first active path column.
%   sol_w is the m-by-L coefficient matrix for L decreasing values in
%   the vector lambda. Each column corresponds to one value of t.
%   groups is a 2-by-G cell array (G >= 2) with names in row 1 and
%   disjoint feature index sets covering 1:m in row 2.
%   ind_groups is G-by-1. Each entry is the first column containing a
%   nonzero coefficient in the group, or zero if the group never enters.

reg_path_length = length(lambda);
num_groups = length(groups);
p = length(sol_w(:,1));

first_instance_found = false(num_groups,1);
ind_groups = zeros(num_groups,1);

% For each group, find the first (largest) hyperparameter for which a
% nonzero feature appears.
for g=1:1:num_groups
    for j=1:1:reg_path_length
        ind_nonzero = (sol_w(:,j) ~= 0).*(1:1:p).';
        first_instance_found(g) = ...
            ~isempty(intersect(ind_nonzero,groups{2,g}));
        if(first_instance_found(g))
            ind_groups(g) = j;
            break;
        end
    end
end