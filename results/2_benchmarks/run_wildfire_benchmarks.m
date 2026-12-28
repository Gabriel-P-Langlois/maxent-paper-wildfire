function out = run_wildfire_benchmarks
%RUN_WILDFIRE_BENCHMARKS Time five repetitions of the ten wildfire paths.
%   Start MATLAB with -singleCompThread from the repository root.
%   out is a new directory under results/generated. Each MAT file holds
%   one timing record. timings.csv gives the individual times and means.

parent = fullfile(fileparts(fileparts(mfilename('fullpath'))),'generated');
if ~isfolder(parent)
    mkdir(parent);
end
out = tempname(parent);
[ok,msg] = mkdir(out);
assert(ok && isempty(msg),'Could not create a new run directory at %s.',out);
diary(fullfile(out,'run.log'));
cleanup = onCleanup(@() diary('off'));
fprintf('Run directory: %s\n',out);
try
    install;
    threads = maxNumCompThreads;
    fprintf('MATLAB %s, %s, %d computational thread(s), %s\n', ...
        version,computer,threads,char(datetime('now')));
    assert(threads==1,'Start MATLAB with -singleCompThread.');
    if ismac
        [~,hardware] = system('sysctl hw.model machdep.cpu.brand_string hw.memsize');
        [~,os] = system('sw_vers');
    elseif ispc
        hardware = getenv('PROCESSOR_IDENTIFIER');
        [~,os] = system('ver');
    else
        [~,hardware] = system('lscpu');
        [~,os] = system('uname -sr');
    end
    fprintf('%s\n%s\n',hardware,os);
    [D,grid] = wildfire_fit_inputs;

    models = ["alpha=0.95"; "alpha=0.4"; "nogl"; "linf"];
    model = [models; models; models(1:2)];
    method = [repmat("npdhg",4,1); repmat("fista",4,1); repmat("cdescent",2,1)];
    times = NaN(numel(model),5);
    for repeat = 1:5
        for k = 1:numel(model)
            seed = 1 + (repeat-1)*numel(model) + k;
            rng(seed,'twister');
            fprintf('START run %d, %s, %s, seed %d\n',repeat,model(k),method(k),seed);
            file = fullfile(out,sprintf('run%d_%s_%s.mat',repeat,model(k),method(k)));
            try
                info = timePath(D,grid,model(k),char(method(k)));
                info.repeat = repeat;
                info.seed = seed;
                save(file,'info');
                if ~info.passed
                    fprintf('FAILED %s, check stopping reasons and solution values.\n',file);
                    continue
                end
                record = load(file,'info');
                times(k,repeat) = record.info.totalSeconds;
            catch err
                fprintf('FAILED %s\n%s\n',file,getReport(err,'extended','hyperlinks','off'));
            end
        end
    end

    % A missing or unsuccessful repetition leaves its mean undefined.
    timings = [table(model,method),array2table(times, ...
        'VariableNames',{'run1','run2','run3','run4','run5'})];
    timings.meanSeconds = mean(times,2);
    writetable(timings,fullfile(out,'timings.csv'));
    assert(all(isfinite(times),'all'),'Incomplete benchmark. See %s.',fullfile(out,'run.log'));
    disp(timings);
catch err
    fprintf('FAILED %s\n',getReport(err,'extended','hyperlinks','off'));
    rethrow(err);
end
end

function info = timePath(D,grid,model,method)
switch model
    case "nogl"
        fit = script_maxent_nogl(D,grid,method);
    case "linf"
        fit = script_maxent_inf(D,grid,method);
    otherwise
        alpha = str2double(extractAfter(model,"="));
        fit = script_maxent_en(D,grid,method,alpha);
end
info = rmfield(fit,{'p','w'});
info.passed = all(fit.reason(2:end)=="solver_test") && ...
    all(isfinite(fit.w),'all') && all(isfinite(fit.p),'all') && ...
    all(fit.p>=0,'all') && all(abs(sum(fit.p,1)-1)<=1e-10) && ...
    isfinite(fit.totalSeconds) && fit.totalSeconds==fit.setupSeconds+sum(fit.seconds);
end
