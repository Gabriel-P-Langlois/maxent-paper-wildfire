function verify_wildfire_inputs
%VERIFY_WILDFIRE_INPUTS Check both fit inputs against data/manifest.csv.
%   Use the same paths as prepare_wildfire_data, including local_settings.m.
%   Stop on a missing file, incorrect byte count or SHA-256 mismatch.

[file,priorFile] = wildfire_input_paths;
inputs = {file,priorFile};
for k = 1:numel(inputs)
    fprintf('Input: %s\n',inputs{k});
    if ~isfile(inputs{k})
        error('maxent:MissingInput','Missing input: %s',inputs{k});
    end
end

root = fileparts(mfilename('fullpath'));
manifest = readtable(fullfile(root,'data','manifest.csv'),'TextType','string');
% The climate file keeps its default manifest key even when stored elsewhere.
keys = ["data/local/clim_fire_freq_12km_w2020_data.h5", ...
        "data/pred_fire_masked_prob_all_mons.h5"];
expected = strings(size(keys));
sizes = zeros(size(keys));
for k = 1:numel(inputs)
    row = manifest(manifest.root == "MaxEnt" & manifest.relative_path == keys(k),:);
    if height(row) ~= 1
        error('maxent:InvalidManifest','Expected one MaxEnt entry for %s.',keys(k));
    end
    info = dir(inputs{k});
    if info.bytes ~= row.bytes
        error('maxent:InputSize','Expected %.0f bytes, found %.0f in %s.', ...
            row.bytes,info.bytes,inputs{k});
    end
    expected(k) = row.sha256;
    sizes(k) = row.bytes;
end

for k = 1:numel(inputs)
    actual = fileSHA256(inputs{k},sizes(k));
    if ~strcmpi(actual,expected(k))
        error('maxent:InputChecksum','SHA-256 mismatch for %s. Expected %s, found %s.', ...
            inputs{k},expected(k),actual);
    end
    fprintf('Verified SHA-256 %s  %s\n',actual,inputs{k});
end
end

function hex = fileSHA256(file,remaining)
[fid,msg] = fopen(file,'rb');
if fid == -1
    error('maxent:InputRead','Cannot open %s. %s',file,msg);
end
cleanup = onCleanup(@() fclose(fid));
digest = java.security.MessageDigest.getInstance('SHA-256');
% Pass raw bytes to Java in 4 MiB blocks.
while remaining > 0
    count = min(remaining,4*1024*1024);
    block = fread(fid,count,'*int8');
    if numel(block) ~= count
        error('maxent:InputRead','Incomplete read of %s. %s',file,ferror(fid));
    end
    digest.update(block);
    remaining = remaining - count;
end
bytes = typecast(digest.digest(),'uint8');
hex = lower(reshape(dec2hex(bytes,2).',1,[]));
end
