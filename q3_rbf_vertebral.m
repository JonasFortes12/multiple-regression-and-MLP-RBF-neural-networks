clear; clc; close all;
addpath('functions');
data_path = 'data/column_3C.dat';


% Read the data file
fid = fopen(data_path, 'r');
raw_data = textscan(fid, '%f %f %f %f %f %f %s');
fclose(fid);

% Extract features (first 6 columns)
X_raw = [raw_data{1}, raw_data{2}, raw_data{3}, raw_data{4}, raw_data{5}, raw_data{6}];
labels = raw_data{7};

N = size(X_raw, 1); % Total number of samples

%(Z-score normalization)
X_norm = (X_raw - mean(X_raw)) ./ std(X_raw);

% Coding labes
% Classes: DH (Disk Hernia) -> 1, SL (Spondylolisthesis) -> 2, NO (Normal) -> 3
unique_labels = {'DH', 'SL', 'NO'};
num_classes = length(unique_labels);
y_true_numeric = zeros(N, 1);
y_one_hot = zeros(N, num_classes);

for i = 1:N
    match_idx = find(strcmp(labels{i}, unique_labels));
    if isempty(match_idx)
        % Fallback check in case the file has full names instead of acronyms
        if strcmpi(labels{i}, 'DiskHernia'), match_idx = 1;
        elseif strcmpi(labels{i}, 'Spondylolisthesis'), match_idx = 2;
        elseif strcmpi(labels{i}, 'Normal'), match_idx = 3;
        end
    end
    y_true_numeric(i) = match_idx;
    y_one_hot(i, match_idx) = 1;
end

% LEAVE-ONE-OUT
fprintf('Starting Leave-One-Out validation on %d samples...\n', N);

% Array to record predictions
y_pred_numeric = zeros(N, 1);

% RBF Hyperparameter: Spread factor (sigma) for the Gaussian activation
sigma = 5;

for test_idx = 1:N

    train_mask = true(N, 1);
    train_mask(test_idx) = false;

    X_train = X_norm(train_mask, :);
    y_train = y_one_hot(train_mask, :);

    X_test  = X_norm(test_idx, :);

    % --- RBF TRAINING ---
    centers = X_train;
    N_train = size(X_train, 1);

    % Compute the Hidden Layer Activation Matrix (Phi) for training data
    % Phi(i, j) = exp(-||x_i - c_j||^2 / (2 * sigma^2))
    dist_sq_train = mspace_dist2(X_train, centers);
    Phi_train = exp(-dist_sq_train / (2 * sigma^2));

    % Add a column of 1s to act as a bias term for output layer weights
    Phi_train = [ones(N_train, 1), Phi_train];

    lambda = 1e-4; %Regularization Factor
    I = eye(size(Phi_train, 2));
    W = (Phi_train' * Phi_train + lambda * I) \ (Phi_train' * y_train);

    % --- RBF PREDICTION ---
    % Compute activation matrix for the single test instance
    dist_sq_test = mspace_dist2(X_test, centers);
    Phi_test = exp(-dist_sq_test / (2 * sigma^2));
    Phi_test = [1, Phi_test]; % Add bias column

    % Calculate output activations
    raw_output = Phi_test * W;

    % Classify (class with maximum activation score)
    [~, predicted_class] = max(raw_output);
    y_pred_numeric(test_idx) = predicted_class;
end

% Calculate overall accuracy
correct_predictions = sum(y_true_numeric == y_pred_numeric);
accuracy = (correct_predictions / N) * 100;

% Generate Confusion Matrix manually to avoid toolbox dependency
confusion_mat = zeros(num_classes, num_classes);
for i = 1:N
    confusion_mat(y_true_numeric(i), y_pred_numeric(i)) = ...
        confusion_mat(y_true_numeric(i), y_pred_numeric(i)) + 1;
end

% Print metrics summary
fprintf('Dataset Size: %d samples\n', N);
fprintf('Spread Parameter (Sigma): %.2f\n', sigma);
fprintf('Overall Classification Accuracy: %.2f%%\n\n', accuracy);

fprintf('Confusion Matrix:\n');
fprintf('               Predicted: DH   Predicted: SL   Predicted: NO\n');
for r = 1:num_classes
    fprintf('Actual %s:      ', unique_labels{r});
    for c = 1:num_classes
        fprintf('%-15d', confusion_mat(r, c));
    end
    fprintf('\n');
end
fprintf('========================================================\n');

% Save Confusion Matrix
figure;
imagesc(confusion_mat);
textStrings = num2str(confusion_mat(:), '%d');
textStrings = strtrim(cellstr(textStrings));
[x_grid, y_grid] = meshgrid(1:num_classes);
hStrings = text(x_grid(:), y_grid(:), textStrings(:), 'HorizontalAlignment', 'center');
midValue = mean(get(gca, 'CLim'));

for i = 1:length(hStrings)
    set(hStrings(i), 'Color', 'r', 'FontSize', 14, 'FontWeight', 'bold');
end

set(gca, 'XTick', 1:num_classes, 'XTickLabel', unique_labels, ...
         'YTick', 1:num_classes, 'YTickLabel', unique_labels, ...
         'TickLength', [0 0]);
xlabel('Predicted Classes');
ylabel('True Classes');
title(sprintf('RBF Confusion Matrix (Accuracy: %.2f%%)', accuracy));

%save figure
if ~exist('report/figures', 'dir')
    mkdir('report/figures');
end
print('report/figures/rbf_confusion_matrix.png', '-dpng');


