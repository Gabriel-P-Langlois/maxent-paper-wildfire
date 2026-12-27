function [file,priorFile] = wildfire_input_paths
%WILDFIRE_INPUT_PATHS Locate the climate file and the supplied prior.
%   The optional local_settings.m script sets dataDir to an absolute
%   directory or a directory relative to the repository root.

root = fileparts(mfilename('fullpath'));
settings = fullfile(root,'local_settings.m');
if isfile(settings)
    dataDir = readDirectory(settings);
    absolute = startsWith(dataDir,filesep);
    if ispc
        absolute = absolute || ~isempty(regexp(dataDir,'^[A-Za-z]:[\\/]','once'));
    end
    if ~absolute
        dataDir = fullfile(root,dataDir);
    end
else
    dataDir = fullfile(root,'data','local');
end
file = fullfile(dataDir,'clim_fire_freq_12km_w2020_data.h5');
priorFile = fullfile(root,'data','pred_fire_masked_prob_all_mons.h5');
end

function dataDir = readDirectory(settings)
dataDir = [];
run(settings);
if ~(ischar(dataDir) && isrow(dataDir) || isStringScalar(dataDir) && ~ismissing(dataDir)) ...
        || strlength(strtrim(dataDir)) == 0
    error('maxent:InvalidDataDirectory','Set dataDir to a directory in %s.',settings);
end
dataDir = char(dataDir);
end
