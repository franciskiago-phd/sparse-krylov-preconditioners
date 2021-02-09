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
        beta = rz_new / (rz_old + 1e-30)
        p = z + beta * p
        rz_old = rz_new

    return x, hist


def gmres(A: sparse.spmatrix, b: np.ndarray, restart: int = 30, tol: float = 1e-8, maxiter: int = 200, M=None):
    n = b.size
    x = np.zeros(n, dtype=float)
    b_norm = np.linalg.norm(b) or 1.0
    hist = []

    apply_M = M if M is not None else (lambda v: v)

    for _ in range(maxiter):
        r = apply_M(b - A @ x)
        beta = float(np.linalg.norm(r))
        hist.append(beta / b_norm)
        if beta / b_norm < tol:
            break

        V = np.zeros((n, restart + 1), dtype=float)
        H = np.zeros((restart + 1, restart), dtype=float)
        cs = np.zeros(restart, dtype=float)
        sn = np.zeros(restart, dtype=float)
        e1 = np.zeros(restart + 1, dtype=float)
        e1[0] = beta
        V[:, 0] = r / beta

        k_final = 0
        for j in range(restart):
            w = apply_M(A @ V[:, j])
            for i in range(j + 1):
                H[i, j] = float(np.dot(w, V[:, i]))
                w = w - H[i, j] * V[:, i]
            H[j + 1, j] = float(np.linalg.norm(w))
            if H[j + 1, j] > 1e-14:
                V[:, j + 1] = w / H[j + 1, j]

            for i in range(j):
                temp = cs[i] * H[i, j] + sn[i] * H[i + 1, j]
                H[i + 1, j] = -sn[i] * H[i, j] + cs[i] * H[i + 1, j]
                H[i, j] = temp

            rho = np.hypot(H[j, j], H[j + 1, j])
            if rho < 1e-30:
                k_final = j
                break
            cs[j] = H[j, j] / rho
            sn[j] = H[j + 1, j] / rho
            H[j, j] = cs[j] * H[j, j] + sn[j] * H[j + 1, j]
            H[j + 1, j] = 0.0

            e1[j + 1] = -sn[j] * e1[j]
            e1[j] = cs[j] * e1[j]
            k_final = j + 1
            hist.append(abs(e1[j + 1]) / b_norm)
            if abs(e1[j + 1]) / b_norm < tol:
                break

        y = np.linalg.solve(H[:k_final, :k_final], e1[:k_final])
        x = x + V[:, :k_final] @ y
        if hist[-1] < tol:
            break

    return x, hist


def bicgstab(A: sparse.spmatrix, b: np.ndarray, tol: float = 1e-8, maxiter: int = 1000, M=None):
    x = np.zeros_like(b, dtype=float)
    r = b - A @ x
    r_hat = r.copy()
    rho_old = 1.0
    alpha = 1.0
    omega = 1.0
    v = np.zeros_like(b, dtype=float)
    p = np.zeros_like(b, dtype=float)
    b_norm = np.linalg.norm(b) or 1.0
    hist = [np.linalg.norm(r) / b_norm]
    apply_M = M if M is not None else (lambda z: z)

    for _ in range(maxiter):
        rho_new = float(np.dot(r_hat, r))
        if abs(rho_new) < 1e-30:
            break
        beta = (rho_new / rho_old) * (alpha / (omega + 1e-30))
        p = r + beta * (p - omega * v)
        phat = apply_M(p)
        v = A @ phat
        denom = float(np.dot(r_hat, v))
        if abs(denom) < 1e-30:
            break
        alpha = rho_new / denom
        s = r - alpha * v
        if np.linalg.norm(s) / b_norm < tol:
            x = x + alpha * phat
            hist.append(float(np.linalg.norm(s) / b_norm))
            break
        shat = apply_M(s)
        t = A @ shat
        tt = float(np.dot(t, t))
        omega = float(np.dot(t, s)) / tt if tt > 1e-30 else 0.0
        x = x + alpha * phat + omega * shat
        r = s - omega * t
        rel = float(np.linalg.norm(r) / b_norm)
        hist.append(rel)
        if rel < tol or abs(omega) < 1e-30:
            break
        rho_old = rho_new

    return x, hist
