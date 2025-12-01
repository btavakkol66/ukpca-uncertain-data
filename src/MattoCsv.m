clear; clc;
% Load the dataset
load('BCICIV_calib_ds1g.mat');  % loads cnt, mrk, etc.

% Initialize
n_samples = size(cnt, 1);
labels = NaN(n_samples, 1);  % default: NaN means no label

% Assign labels at marker positions
for i = 1:length(mrk.pos)
    pos = mrk.pos(i);
    if pos >= 1 && pos <= n_samples
        labels(pos) = mrk.y(i);  % values are -1 or 1
    end
end

% Convert labels to cell array with strings (so NaNs become empty in Excel)
label_cells = cell(n_samples, 1);
for i = 1:n_samples
    if ~isnan(labels(i))
        label_cells{i} = labels(i);  % keep -1 or 1
    else
        label_cells{i} = '';  % blank if no label
    end
end

% Convert EEG data to table
T = array2table(cnt);

% Rename EEG channel columns (e.g., Ch1, Ch2, ..., ChN)
n_channels = size(cnt, 2);
for i = 1:n_channels
    T.Properties.VariableNames{i} = sprintf('Ch%d', i);
end

% Add label column
T.Label = label_cells;

% Export to Excel
writetable(T, 'BCICIV_full_data.xlsx');
disp('✅ Full EEG data with -1/1 labels and blanks exported to BCICIV_full_data.xlsx');
