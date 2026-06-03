clear; clc; close all;

% Dataset definition for the XOR gate
X = [0 0;
     0 1;
     1 0;
     1 1];

% Target Outputs (y):
y = [0;
     1;
     1;
     0];

% Network Architecture Configuration
input_layer_size  = 2;
hidden_layer_size = 2;
output_layer_size = 1;

% Hyperparameters
learning_rate = 0.5;    % Step size for gradient descent
epochs = 5000;
error_threshold = 1e-4; % Stopping criterion based on Mean Squared Error (MSE)

% Weight and Bias Initialization (Random values between -1 and 1)
W1 = 2 * rand(input_layer_size, hidden_layer_size) - 1;
b1 = 2 * rand(1, hidden_layer_size) - 1;

% Weights from Hidden to Output Layer
W2 = 2 * rand(hidden_layer_size, output_layer_size) - 1;
b2 = 2 * rand(1, output_layer_size) - 1;

% Array to track the evolution of the Mean Squared Error (MSE)
loss_history = zeros(epochs, 1);

% Training Loop using Backpropagation
fprintf('Training the MLP network for XOR...\n');

for epoch = 1:epochs
    % --- FORWARD PROPAGATION ---
    % Hidden layer activation
    Z1 = X * W1 + repmat(b1, size(X, 1), 1);
    A1 = 1 ./ (1 + exp(-Z1)); % Sigmoid activation function

    % Output layer activation
    Z2 = A1 * W2 + repmat(b2, size(A1, 1), 1);
    A2 = 1 ./ (1 + exp(-Z2)); % Sigmoid activation function

    % --- ERROR EVALUATION ---
    error = y - A2;
    mse = mean(error .^ 2);
    loss_history(epoch) = mse;

    % Check stopping condition
    if mse < error_threshold
        loss_history = loss_history(1:epoch); % Truncate array
        fprintf('Convergence reached at epoch %d! MSE: %.6f\n', epoch, mse);
        break;
    end

    % --- BACKPROPAGATION (Gradient Descent) ---
    % Output layer error gradient (Delta2)
    % Derivative of sigmoid: f'(z) = f(z) * (1 - f(z)) = A2 * (1 - A2)
    delta2 = error .* (A2 .* (1 - A2));

    % Hidden layer error gradient (Delta1)
    delta1 = (delta2 * W2') .* (A1 .* (1 - A1));

    % --- WEIGHT & BIAS UPDATES ---
    W2 = W2 + learning_rate * (A1' * delta2);
    b2 = b2 + learning_rate * sum(delta2, 1);

    W1 = W1 + learning_rate * (X' * delta1);
    b1 = b1 + learning_rate * sum(delta1, 1);
end

if epoch == epochs
    fprintf('Training completed after maximum epochs (%d). Final MSE: %.6f\n', epochs, mse);
end


% Plotting the Training Performance (Loss Curve)
figure;
plot(1:length(loss_history), loss_history, 'LineWidth', 2, 'Color', [0.85 0.33 0.1]);
grid on;
xlabel('Epochs');
ylabel('Mean Squared Error (MSE)');
title('MLP Training Convergence Curve (XOR Gate)');

% Save figure
if ~exist('report/figures', 'dir')
    mkdir('report/figures');
end
print('report/figures/mlp_convergence.png', '-dpng');


fprintf('The network is now trained. Test it with your inputs.\n');

while true
    x1 = input('Enter value for x1 (0 or 1, or -1 to exit): ');

    % Break condition checking x1
    if x1 == -1
        break;
    end

    x2 = input('Enter value for x2 (0 or 1): ');

    user_input = [x1, x2];

    % Hidden layer calculation
    z1_test = user_input * W1 + b1;
    a1_test = 1 ./ (1 + exp(-z1_test));

    % Output layer calculation
    z2_test = a1_test * W2 + b2;
    network_output = 1 ./ (1 + exp(-z2_test));

    % --- DISPLAY RESULTS ---
    fprintf('\n  [Results for Input XOR(%d, %d)]:\n', x1, x2);
    fprintf('  Raw Network Output: %.4f\n', network_output);
    fprintf('  Predicted Logic Gate Output: %d\n', round(network_output));
    fprintf('--------------------------------------------------------\n\n');
end
