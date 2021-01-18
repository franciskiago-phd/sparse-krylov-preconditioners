import numpy as np
from scipy import sparse


def jacobi_preconditioner(A: sparse.spmatrix):
    diag = A.diagonal().copy()
    diag[np.abs(diag) < 1e-14] = 1.0
    inv_diag = 1.0 / diag
    return lambda r: inv_diag * r


def cg(A: sparse.spmatrix, b: np.ndarray, tol: float = 1e-8, maxiter: int = 1000, M=None):
    x = np.zeros_like(b, dtype=float)
    r = b - A @ x
    z = M(r) if M is not None else r.copy()
    p = z.copy()
    rz_old = float(np.dot(r, z))
    b_norm = np.linalg.norm(b) or 1.0
    hist = [np.linalg.norm(r) / b_norm]

    for _ in range(maxiter):
        Ap = A @ p
        denom = float(np.dot(p, Ap))
        if abs(denom) < 1e-30:
            break
        alpha = rz_old / denom
        x = x + alpha * p
        r = r - alpha * Ap
        rel = float(np.linalg.norm(r) / b_norm)
        hist.append(rel)
        if rel < tol:
            break
        z = M(r) if M is not None else r.copy()
        rz_new = float(np.dot(r, z))
        beta = rz_new / rz_old
        p = z + beta * p
        rz_old = rz_new

    return x, hist
