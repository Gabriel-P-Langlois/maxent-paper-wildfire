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

    [model,method] = MaxentSettings.benchmarks();
    models = unique(model);
    for repeat = 1:MaxentSettings.repetitions
        history = cell(size(models));
        for k = 1:numel(model)
            seed = 1 + (repeat-1)*numel(model) + k;
            rng(seed,'twister');
            fprintf('START run %d, %s, %s, seed %d\n',repeat,model(k),method(k),seed);
            file = fullfile(out,sprintf('run%d_%s_%s.mat',repeat,model(k),method(k)));
            try
                fit = timePath(D,grid,model(k),char(method(k)));
                idx = find(models==model(k));
                [info,history{idx}] = check_wildfire_fit(D,fit,history{idx});
                clear fit
                if ~any(model(k+1:end)==model(k))
                    history{idx} = [];
                end
                info.repeat = repeat;
                info.seed = seed;
                save(file,'info');
                if ~info.valid
                    fprintf('FAILED %s, invalid solution or timing data.\n',file);
                    continue
                end
                fprintf('%s: %d reached the cap, %d did not converge, %d failed independent checks.\n', ...
                    file,nnz(info.atLimit),nnz(info.reason=="iteration_limit_reached"), ...
                    nnz(~info.accuracy.passed));
            catch err
                fprintf('FAILED %s\n%s\n',file,getReport(err,'extended','hyperlinks','off'));
            end
        end
    end

    timings = write_wildfire_timings(out,model,method);
    disp(timings);
catch err
    fprintf('FAILED %s\n',getReport(err,'extended','hyperlinks','off'));
    rethrow(err);
end
clear cleanup  % Close the diary before checking run.log.
verify_wildfire_benchmarks(out);
end

function fit = timePath(D,grid,model,method)
switch model
    case "nogl"
        fit = script_maxent_nogl(D,grid,method);
    case "linf"
        fit = script_maxent_inf(D,grid,method);
    otherwise
        alpha = str2double(extractAfter(model,"="));
        fit = script_maxent_en(D,grid,method,alpha);
end
end
