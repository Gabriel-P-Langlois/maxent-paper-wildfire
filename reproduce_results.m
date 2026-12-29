function out = reproduce_results
%REPRODUCE_RESULTS Run the six wildfire fits with NPDHG.
%   out = reproduce_results creates a new directory in results/generated.
%   The run log and fit settings are in out. The drivers write their
%   MAT files to separate folders under data/generated_data inside out.

root = fileparts(mfilename('fullpath'));
parent = fullfile(root,'results','generated');
if ~isfolder(parent)
    mkdir(parent);
end
out = tempname(parent);
[ok,msg] = mkdir(out);
assert(ok && isempty(msg),'Could not create a new run directory at %s.',out);
fprintf('Run directory: %s\n',out);

previousPath = path;
previousDiary = get(0,'Diary');
previousFile = get(0,'DiaryFile');
cleanup = onCleanup(@() restoreSession(previousPath,previousDiary,previousFile));
diary(fullfile(out,'run.log'));
try
    fprintf('MATLAB %s, %s\nOutput: %s\n',version,char(datetime('now')),out);
    install;
    [D,reg_path] = wildfire_fit_inputs;
    folder = fullfile(out,'data','generated_data');
    mkdir(folder);
    fits = fullfile(root,'results','1_fits');
    % Keep the driver options and the shared path settings with the run.
    copyfile(fullfile(root,'MaxentSettings.m'),fullfile(out,'MaxentSettings.txt'));
    copyfile(which('solve_maxent'),fullfile(out,'solve_maxent.txt'));
    copyfile(fullfile(root,'reproduce_results.m'),fullfile(out,'reproduce_results.txt'));
    copyfile(fullfile(fits,'wildfire_fit_inputs.m'),fullfile(out,'wildfire_fit_inputs.txt'));
    copyfile(fullfile(fits,'fit_wildfire_path.m'),fullfile(out,'fit_wildfire_path.txt'));

    drivers = {@script_maxent_en,@script_maxent_nogl,@script_maxent_inf};
    for k = 1:numel(drivers)
        name = func2str(drivers{k});
        source = fullfile(fits,[name '.m']);
        assert(strcmp(which(name),source),'Unexpected driver on path: %s',name);
        copyfile(source,fullfile(out,[name '.txt']));
    end

    for alpha = [MaxentSettings.benchmarkAlphas MaxentSettings.additionalFitAlphas]
        fprintf('START elastic net alpha=%g, NPDHG\n',alpha);
        fit = script_maxent_en(D,reg_path,'npdhg',alpha);
        save_wildfire_fit(folder,fit,D.mask);
        clear fit
    end
    fprintf('START group lasso, NPDHG\n');
    fit = script_maxent_nogl(D,reg_path,'npdhg');
    save_wildfire_fit(folder,fit,D.mask);
    clear fit
    fprintf('START infinity norm, NPDHG\n');
    fit = script_maxent_inf(D,reg_path,'npdhg');
    save_wildfire_fit(folder,fit,D.mask);
    fprintf('Saved results in %s\n',folder);
catch err
    fprintf('FAILED %s\n',getReport(err,'extended','hyperlinks','off'));
    rethrow(err);
end
end

function restoreSession(oldPath,oldDiary,oldFile)
diary off
path(oldPath);
if strcmp(oldDiary,'on')
    diary(oldFile);
end
end
