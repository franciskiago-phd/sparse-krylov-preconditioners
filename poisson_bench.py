import numpy as np
from scipy import sparse
from krylov import cg, gmres, bicgstab, jacobi_preconditioner


def assemble_anisotropic_poisson(nx: int, ny: int, kx: float = 1.0, ky: float = 0.25):
    dx = 1.0 / (nx + 1)
    dy = 1.0 / (ny + 1)
    tx = kx / (dx * dx)
    ty = ky / (dy * dy)

    Ix = sparse.eye(nx, format="csr")
    Iy = sparse.eye(ny, format="csr")
    Dx = sparse.diags([-tx, 2.0 * tx, -tx], [-1, 0, 1], shape=(nx, nx), format="csr")
    Dy = sparse.diags([-ty, 2.0 * ty, -ty], [-1, 0, 1], shape=(ny, ny), format="csr")
    A = sparse.kron(Iy, Dx, format="csr") + sparse.kron(Dy, Ix, format="csr")

    xs = np.linspace(dx, 1.0 - dx, nx)
    ys = np.linspace(dy, 1.0 - dy, ny)
    X, Y = np.meshgrid(xs, ys)
    u_exact = np.sin(np.pi * X) * np.sin(np.pi * Y)
    rhs = (kx + ky) * (np.pi ** 2) * u_exact
    return A, rhs.ravel(), u_exact.ravel()


if __name__ == "__main__":
    A, b, u_ex = assemble_anisotropic_poisson(32, 32, kx=4.0, ky=0.5)
    M = jacobi_preconditioner(A)
    for name, fn in [("CG", cg), ("GMRES", gmres), ("BiCGSTAB", bicgstab)]:
        sol, hist = fn(A, b, tol=1e-9, M=M)
        err = np.linalg.norm(sol - u_ex, ord=np.inf)
        print(f"{name:10s} iters={len(hist)-1:4d} rel_res={hist[-1]:.2e} max_err={err:.2e}")
