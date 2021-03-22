# Sparse Krylov Preconditioners

From-scratch Python implementations of Preconditioned Conjugate Gradient (CG), restarted GMRES(m) with Givens orthogonalization, and BiCGSTAB tested on anisotropic 2D elliptic PDE discretizations.

## Contents

- `krylov.py`: Jacobi preconditioning and iterative Krylov subspace solvers (`cg`, `gmres`, `bicgstab`).
- `poisson_bench.py`: 2D anisotropic Poisson matrix generator and solver convergence comparison.
- `test_krylov.py`: Residual and direct-solve error verification tests.

## Usage

```bash
python poisson_bench.py
pytest -q
```
