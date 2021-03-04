import numpy as np
from poisson_bench import assemble_anisotropic_poisson
from krylov import cg, gmres, bicgstab, jacobi_preconditioner


def test_krylov_solvers_agree_on_anisotropic_poisson():
    A, b, _ = assemble_anisotropic_poisson(18, 18, kx=3.0, ky=0.4)
    M = jacobi_preconditioner(A)
    ref = np.linalg.solve(A.toarray(), b)

    for solver in (cg, gmres, bicgstab):
        x, hist = solver(A, b, tol=1e-10, M=M)
        assert hist[-1] < 1e-8
        assert np.linalg.norm(x - ref) / np.linalg.norm(ref) < 1e-7
