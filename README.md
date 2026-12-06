# RGN

MATLAB implementation of Riemannian Gauss-Newton (RGN) for low-rank matrix recovery from linear measurements, proposed in

> *Quadratic Convergence of Riemannian Gauss-Newton for Low-Rank Matrix Recovery with Rank-Optimal Sample Complexity*.

## Requirements

- MATLAB (tested with R2023b)
- [Tensor Toolbox for MATLAB](https://www.tensortoolbox.org/), added to the MATLAB path

## Quick start

Run `demo.m` in MATLAB. It recovers a 100 × 100 matrix of rank r = 5 and condition number 2 from m = ⌈3.5 (n1 + n2 − r) r⌉ Gaussian measurements, prints the relative error at each iteration, and plots the relative error against the iteration number.

## Usage

```matlab
[Xrec, iter, time, relative_error] = RGN(y, A, m, n1, n2, r, max_iter, tol, trace_show, X_true);
```

- `y`: m × 1 measurements, `y = A * X_true(:)`
- `A`: m × (n1 n2) sensing matrix, whose i-th row is `vec(A_i)'`
- `r`: target rank
- `max_iter`, `tol`: maximum number of iterations and tolerance on the relative error
- `trace_show`: print iteration information when true
- `X_true`: ground truth, used only to record the relative error

Outputs are the recovered matrix, the number of iterations, the cumulative runtime and the relative error ‖X − X_true‖_F / ‖X_true‖_F after the spectral initialization and each iteration.

## Files

```
demo.m            minimal example
RGN.m   RGN algorithm
```

