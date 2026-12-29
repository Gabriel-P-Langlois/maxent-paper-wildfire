function file = benchmark_file(out,repeat,model,method)
%BENCHMARK_FILE Locate one saved path in a benchmark directory.
file = fullfile(out,sprintf('run_%02d_%s_%s.mat',repeat,wildfire_model_name(model),method));
end
