function timings = write_wildfire_timings(out,model,method)
%WRITE_WILDFIRE_TIMINGS Include each completed path regardless of convergence.
runs = 1:MaxentSettings.repetitions;
times = NaN(numel(model),numel(runs));
for k = 1:numel(model)
    for j = runs
        file = fullfile(out,sprintf('run%d_%s_%s.mat',j,model(k),method(k)));
        if ~isfile(file), continue; end
        record = load(file,'info');
        if record.info.valid
            times(k,j) = record.info.totalSeconds;
        end
    end
end
timings = [table(model,method),array2table(times,'VariableNames',"run"+string(runs))];
timings.meanSeconds = mean(times,2);
writetable(timings,fullfile(out,'timings.csv'));
assert(all(isfinite(times),'all'),'maxent:IncompleteBenchmark', ...
    'Incomplete benchmark. See %s.',fullfile(out,'run.log'));
end
