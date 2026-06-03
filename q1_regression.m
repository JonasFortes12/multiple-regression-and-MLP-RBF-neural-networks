clear; clc; close all;

% Dataset definition
D = [122 139 0.115;
     114 126 0.120;
     086 090 0.105;
     134 144 0.090;
     146 163 0.100;
     107 136 0.120;
     068 061 0.105;
     117 062 0.080;
     071 041 0.100;
     098 120 0.115];

% Splitting regressor variables (X) and the dependent variable (y)
X_raw = D(:, 1:2); % Features x1 and x2
y = D(:, 3);       % dependent variable y

N = size(D, 1);    % Number of samples

% (column of 1s) to matrix X
X = [ones(N, 1), X_raw];

% Normal Equation (Least Squares Method)
beta = (X' * X) \ (X' * y);

% Model prediction for the training data
y_pred = X * beta;

% Calculation of the Coefficient of Determination (R²)
y_mean = mean(y);
SSE = sum((y - y_pred).^2);     % Sum of Squared Errors (Residuals)
SST = sum((y - y_mean).^2);     % Total Sum of Squares
R2 = 1 - (SSE / SST);

% Print Results
fprintf('Estimated Plane Equation:\n');
fprintf('y = %.6f + (%.6f)*x1 + (%.6f)*x2\n\n', beta(1), beta(2), beta(3));
fprintf('Parameters:\n');
fprintf('  Beta_0   = %.6f\n', beta(1));
fprintf('  Beta_1   = %.6f\n', beta(2));
fprintf('  Beta_2   = %.6f\n\n', beta(3));
fprintf('Model Evaluation:\n');
fprintf('  Sum of Squared Errors (SSE)      = %.6f\n', SSE);
fprintf('  Total Sum of Squares (SST)       = %.6f\n', SST);
fprintf('  Coefficient of Determination (R²)= %.4f (%.2f%%)\n', R2, R2*100);
fprintf('========================================================\n');


figure;
plot3(X_raw(:,1), X_raw(:,2), y, 'ro', 'MarkerSize', 8, 'MarkerFaceColor', 'r');
hold on;

% Create a grid to plot the fitted regression plane
[x1_grid, x2_grid] = meshgrid(linspace(min(X_raw(:,1))-10, max(X_raw(:,1))+10, 20), ...
                              linspace(min(X_raw(:,2))-10, max(X_raw(:,2))+10, 20));
y_grid = beta(1) + beta(2).*x1_grid + beta(3).*x2_grid;

surf(x1_grid, x2_grid, y_grid, 'FaceAlpha', 0.5, 'EdgeColor', 'none');
grid on;
xlabel('Regressor Variable x1');
ylabel('Regressor Variable x2');
zlabel('Dependent Variable y');
title(sprintf('Multiple Linear Regression Plane (R^2 = %.4f)', R2));
legend('Actual Data', 'Estimated Plane');

% Save figure
if ~exist('report/figures', 'dir')
    mkdir('report/figures');
end
print('report/figures/plano_regressao.png', '-dpng');
