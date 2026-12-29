function name = wildfire_model_name(model)
%WILDFIRE_MODEL_NAME Convert a fit identifier to a file or directory name.
model = char(model);
switch model
    case 'nogl'
        name = 'group_lasso';
    case 'linf'
        name = 'infinity_norm';
    otherwise
        assert(startsWith(model,'alpha='),'Unknown model: %s',model);
        alpha = str2double(model(7:end));
        label = sprintf('%.2f',alpha);
        if str2double(label) ~= alpha
            label = model(7:end);
        end
        name = ['elastic_net_alpha_' strrep(label,'.','')];
end
end
