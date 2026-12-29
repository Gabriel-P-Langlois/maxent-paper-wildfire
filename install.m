function install
%INSTALL Add the MaxEnt functions and available examples to this MATLAB session.

root = fileparts(mfilename('fullpath'));
src = fullfile(root,'src');
solvers = fullfile(src,'optimization_algorithms');
results = fullfile(root,'results');
addpath(root,results,fullfile(results,'fits'),fullfile(results,'benchmarks'), ...
        fullfile(src,'data_processing'),solvers, ...
        fullfile(solvers,'proximal_operators'), ...
        fullfile(solvers,'convergence_criteria'));

examples = fullfile(root,'examples');
if isfolder(examples)
    addpath(examples);
end
end
