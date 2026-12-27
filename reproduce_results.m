function out = reproduce_results
%REPRODUCE_RESULTS Run the three wildfire scripts with their current settings.
%   out = reproduce_results creates a new directory in results/generated.
%   The run log and script settings are in out. The scripts write their
%   MAT files to data/generated_data inside out.

root = fileparts(mfilename('fullpath'));
parent = fullfile(root,'results','generated');
if ~isfolder(parent)
    mkdir(parent);
end
out = tempname(parent);
[ok,msg] = mkdir(out);
assert(ok && isempty(msg),'Could not create a new run directory at %s.',out);
fprintf('Run directory: %s\n',out);

previousFolder = pwd;
previousPath = path;
previousDiary = get(0,'Diary');
previousFile = get(0,'DiaryFile');
cleanup = onCleanup(@() restoreSession(previousFolder,previousPath,previousDiary,previousFile));
diary(fullfile(out,'run.log'));
try
    fprintf('MATLAB %s, %s\nOutput: %s\n',version,char(datetime('now')),out);
    inputs = {fullfile(root,'data','local','clim_fire_freq_12km_w2020_data.h5'), ...
              fullfile(root,'data','pred_fire_masked_prob_all_mons.h5')};
    for k = 1:numel(inputs)
        fprintf('Input: %s\n',inputs{k});
        if ~isfile(inputs{k})
            error('maxent:MissingInput','Missing input: %s',inputs{k});
        end
    end

    install;
    fits = fullfile(root,'results','1_fits');
    addpath(fits);
    % The scripts save relative to the working directory.
    mkdir(fullfile(out,'data','generated_data'));
    cd(out);
    scripts = {'script_maxent_en','script_maxent_nogl','script_maxent_inf'};
    for k = 1:numel(scripts)
        name = scripts{k};
        source = fullfile(fits,[name '.m']);
        assert(strcmp(which(name),source),'Unexpected script on path: %s',name);
        % Keep the exact driver options and parameter definitions for this run.
        copyfile(source,fullfile(out,[name '.txt']));
        fprintf('START %s\n',name);
        runFit(name);
        fprintf('FINISHED %s\n',name);
    end
    fprintf('Saved results in %s\n',fullfile(out,'data','generated_data'));
catch err
    fprintf('FAILED %s\n',getReport(err,'extended','hyperlinks','off'));
    rethrow(err);
end
end

function runFit(name)
% Give each script a separate workspace without changing its working folder.
switch name
    case 'script_maxent_en'
        script_maxent_en
    case 'script_maxent_nogl'
        script_maxent_nogl
    case 'script_maxent_inf'
        script_maxent_inf
end
end

function restoreSession(folder,oldPath,oldDiary,oldFile)
diary off
cd(folder);
path(oldPath);
set(0,'DiaryFile',oldFile,'Diary',oldDiary);
end
