function [Xrec, t, elapsedTime, relative_error] = RGN(y, A, m, n1, n2, r, max_iter, tol, trace_show, X_true)
% RGN  Riemannian Gauss-Newton for low-rank matrix recovery from linear
% measurements y = A*vec(X_true), with spectral initialization.
%
% Inputs:
%   y          - m-by-1 measurement vector
%   A          - m-by-(n1*n2) sensing matrix, row i is vec(A_i)'
%   m, n1, n2  - number of measurements and matrix dimensions
%   r          - target rank
%   max_iter   - maximum number of iterations
%   tol        - stop when the relative error falls below tol
%   trace_show - print the relative error at each iteration if true
%   X_true     - ground-truth matrix, used only to record the error
%
% Outputs:
%   Xrec           - recovered n1-by-n2 rank-r matrix
%   t              - number of iterations performed
%   elapsedTime    - cumulative runtime (s) after initialization and each iteration
%   relative_error - ||X - X_true||_F / ||X_true||_F, same indexing as elapsedTime
%
% RGN implemented with Tensor Toolbox (https://www.tensortoolbox.org/),
% which must be on the MATLAB path. The Tensor Toolbox based construction of
% the least squares subproblem (tensor/tenmat/ttm) follows the public code of
% RISRO.
benchmark_timer = tic;
y = y(:);

%% spectral initialization
A_tensor = tensor(reshape(A,[m,n1,n2]));
A1 = tenmat(A_tensor,1);
tildeX = reshape(A1.data'*y,[n1,n2]);
[U,S,V] = svds(tildeX,r);
Xrec = U*S*V';
Uperp = null(U');
Vperp = null(V');

norm_Xtrue = norm(X_true,'fro');
relative_error(1) = norm(Xrec-X_true,'fro')/norm_Xtrue;
elapsedTime(1) = toc(benchmark_timer);

for t = 1:max_iter
    % Solve the RGN equation
    myU = ttm(A_tensor, U', 2);
    myV = ttm(A_tensor, V', 3);
    tildeD = tenmat(ttm(myU, V', 3), 1);
    tildeE1 = tenmat(ttm(myV, Uperp', 2), 1);
    tildeE2 = tenmat(ttm(myU, Vperp', 3), 1);
    tildeA = [tildeD.data, tildeE1.data, tildeE2.data];

    gamma = (tildeA'*tildeA) \ (tildeA'*y);
    D = reshape(gamma(1:r*r), [r,r]);
    E1 = reshape(gamma(r^2+1:r^2+r*(n1-r)), [n1-r,r]);
    E2 = reshape(gamma(r^2+r*(n1-r)+1:(n1+n2-r)*r), [r,n2-r]);
    E2 = E2';

    % Fixed-rank retraction
    [Q1, R1] = qr(Uperp*E1, 0);
    [Q2, R2] = qr(Vperp*E2, 0);
    M = [D, R2'; R1, zeros(r,r)];
    [Um, Sm, Vm] = svds(M,r);
    U = [U, Q1] * Um;
    V = [V, Q2] * Vm;

    Xrec = U*Sm*V';
    Uperp = null(U');
    Vperp = null(V');

    relative_error(t+1) = norm(Xrec-X_true,'fro')/norm_Xtrue;
    elapsedTime(t+1) = toc(benchmark_timer);

    if trace_show
        fprintf(['Iteration %4d,', 'relative error = %.2e\n'], t,relative_error(t+1));
    end

    if relative_error(t+1) < tol || relative_error(t+1) > 5
        break
    end

end

end
