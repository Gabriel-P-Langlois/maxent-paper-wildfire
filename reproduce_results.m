function out = reproduce_results
%REPRODUCE_RESULTS Run the six wildfire fits with NPDHG.
%   out = reproduce_results creates a new directory in results/generated/fits.
%   The run log and fit settings are in out. The drivers write their
%   MAT files to one subdirectory per model inside out.

root = fileparts(mfilename('fullpath'));
previousPath = path;
previousDiary = get(0,'Diary');
previousFile = get(0,'DiaryFile');
cleanup = onCleanup(@() restoreSession(previousPath,previousDiary,previousFile));
install;
out = new_wildfire_run('fits');
diary(fullfile(out,'run.log'));
try
    fprintf('MATLAB %s, %s\nOutput: %s\n',version,char(datetime('now')),out);
    [D,reg_path] = wildfire_fit_inputs;
    fits = fullfile(root,'results','fits');
    snapshots = fullfile(out,'source');
    mkdir(snapshots);
    % Keep the driver options and the shared path settings with the run.
    copyfile(fullfile(root,'MaxentSettings.m'),fullfile(snapshots,'MaxentSettings.txt'));
    copyfile(which('solve_maxent'),fullfile(snapshots,'solve_maxent.txt'));
    copyfile(fullfile(root,'reproduce_results.m'),fullfile(snapshots,'reproduce_results.txt'));
    copyfile(fullfile(fits,'wildfire_fit_inputs.m'),fullfile(snapshots,'wildfire_fit_inputs.txt'));
    copyfile(fullfile(fits,'fit_wildfire_path.m'),fullfile(snapshots,'fit_wildfire_path.txt'));

    drivers = {@script_maxent_en,@script_maxent_nogl,@script_maxent_inf};
    for k = 1:numel(drivers)
        name = func2str(drivers{k});
        source = fullfile(fits,[name '.m']);
        assert(strcmp(which(name),source),'Unexpected driver on path: %s',name);
        copyfile(source,fullfile(snapshots,[name '.txt']));
    end

    for alpha = [MaxentSettings.benchmarkAlphas MaxentSettings.additionalFitAlphas]
        fprintf('START elastic net alpha=%g, NPDHG\n',alpha);
        fit = script_maxent_en(D,reg_path,'npdhg',alpha);
        save_wildfire_fit(out,fit,D.mask);
        clear fit
    end
    fprintf('START group lasso, NPDHG\n');
    fit = script_maxent_nogl(D,reg_path,'npdhg');
    save_wildfire_fit(out,fit,D.mask);
    clear fit
    fprintf('START infinity norm, NPDHG\n');
    fit = script_maxent_inf(D,reg_path,'npdhg');
    save_wildfire_fit(out,fit,D.mask);
    fprintf('Saved results in %s\n',out);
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
