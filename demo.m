% Demo: recover a rank-r matrix from Gaussian linear measurements by RGN.
% Requires Tensor Toolbox (https://www.tensortoolbox.org/) on the MATLAB path.
clear; clc; close all;

n1 = 100; n2 = 100; r = 5;
condition_number = 2;
singular_values = linspace(condition_number, 1, r);
oversampling = 3.5;
m = min(n1*n2, ceil(oversampling*(n1+n2-r)*r));

%% Generate observations
L = randn(n1,r);
[U, ~, ~] = svd(L,'econ');
R = randn(n2,r);
[V, ~, ~] = svd(R,'econ');
X_true = U * diag(singular_values) * V';
A = randn(m, n1*n2) / sqrt(m);
y = A * X_true(:);

%% RGN
max_iter = 100; tol = 1e-10; trace_show = 1;
[X_RGN, iter_RGN, time_RGN, relative_error_RGN] = RGN(y, A, m, n1, n2, r, max_iter, tol, trace_show, X_true);

fprintf('\nn1 = %d, n2 = %d, r = %d, m = %d\n', n1, n2, r, m);
fprintf('Iterations: %d, relative error: %.2e, runtime: %.2f s\n', ...
    iter_RGN, relative_error_RGN(end), time_RGN(end));

%% Plot
figure;
semilogy(0:iter_RGN, relative_error_RGN, 'r-o', 'LineWidth', 2);
grid on;
xlabel('Iteration Number');
ylabel('Relative Error');
title('RGN');
