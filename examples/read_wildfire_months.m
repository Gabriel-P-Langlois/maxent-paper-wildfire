function months = read_wildfire_months(file,monthIndices)
%READ_WILDFIRE_MONTHS Read the unscaled SMLFire 12 km monthly file.
%   months = read_wildfire_months(file) returns 444 tables in a cell array,
%   from January 1984 through December 2020. Each table keeps all grid cells.
%   months = read_wildfire_months(file,monthIndices) reads the requested
%   zero-based indices in order. For example, use 0:11 for 1984.
%
%   The first 35 variables follow data/features.csv sorted by index.
%   The remaining variables give the original fire count, month index,
%   region code, grid indices, first day of the month and a code 0 flag.

if nargin < 2
    monthIndices = 0:443;
end
validateattributes(monthIndices,{'double'},{'vector','integer','>=',0,'<=',443});

% Select columns in block order, as in the predictor table in the data guide.
names0 = string(h5read(file,'/df/block0_items'));
names1 = string(h5read(file,'/df/block1_items'));
names2 = string(h5read(file,'/df/block2_items'));
names = deblank([names0(:); names1(:); names2(:)]);
keep = 1:numel(names);
keep([4 6 7 9 11 12 13 14 30 35 38]) = [];
variables = cellstr(names(keep).');

cellsPerMonth = 155*208;
months = cell(numel(monthIndices),1);
for k = 1:numel(monthIndices)
    m = monthIndices(k);
    first = [1 1+m*cellsPerMonth];
    b0 = double(h5read(file,'/df/block0_values',first,[38 cellsPerMonth])).';
    b1 = double(h5read(file,'/df/block1_values',first,[8 cellsPerMonth])).';
    b2 = double(h5read(file,'/df/block2_values',first,[5 cellsPerMonth])).';
    values = [b0 b1 b2];
    T = array2table(values(:,keep),'VariableNames',variables);
    assert(all(T.month == m),'Unexpected month index in the SMLFire file.');
    T.date = repmat(datetime(1984,1,1) + calmonths(m),cellsPerMonth,1);
    T.unmatched = T.reg_indx == 0;
    months{k} = T;
end
end
