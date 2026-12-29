classdef MaxentSettings
    %MAXENTSETTINGS Shared solver defaults and wildfire experiments.
    properties (Constant)
        maxIters = 50000
        firstCheck = 40
        tol = 1e-5
        tightTol = 1e-7  % Two-cell example and tighter solver tests
        massTol = 1e-10
        screening = true
        npdhgRestart = true
        fistaRestart = true
        % Direct NPDHG calls default to no restart. The drivers enable it.
        directNpdhgRestart = false
        linearAlphaMax = 0.55
        initialAlphaFloor = 0.05

        grid = [1-(0:50)/100, 0.5-(1:90)/200]
        benchmarkAlphas = [0.95 0.40]
        additionalFitAlphas = [0.15 0.05]
        repetitions = 5
    end

    methods (Static)
        function [model,method] = benchmarks
            elastic = "alpha=" + string(MaxentSettings.benchmarkAlphas(:));
            models = [elastic; "nogl"; "linf"];
            model = [models; models; elastic];
            method = [repmat("npdhg",size(models)); repmat("fista",size(models)); ...
                repmat("cdescent",size(elastic))];
        end
    end
end
