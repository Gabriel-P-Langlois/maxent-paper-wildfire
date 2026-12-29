function out = new_wildfire_run(kind)
%NEW_WILDFIRE_RUN Create a dated output directory, preserving earlier runs.
switch kind
    case 'fits'
        prefix = sprintf('npdhg_%d',numel(MaxentSettings.grid));
    case 'benchmarks'
        prefix = sprintf('%d_runs',MaxentSettings.repetitions);
    otherwise
        error('Unknown run type: %s',kind);
end
src = fileparts(fileparts(mfilename('fullpath')));
parent = fullfile(fileparts(src),'results',kind);
stamp = char(datetime('now','Format','yyyy-MM-dd_HHmmss'));
base = fullfile(parent,[prefix '_' stamp]);
out = base;
n = 1;
while isfolder(out)
    n = n+1;
    out = sprintf('%s_%02d',base,n);
end
[ok,msg] = mkdir(out);
assert(ok && isempty(msg),'Could not create a new run directory at %s.',out);
fprintf('Run directory: %s\n',out);
end
