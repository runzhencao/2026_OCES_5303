"""Sparse direct equilibrium for the periodic Q4 cell on non-CUDA runtimes."""
from functools import lru_cache
from itertools import product

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu


@lru_cache(maxsize=2)
def mesh(n):
    nodes = np.arange(n * n, dtype=np.int32).reshape(n, n)
    corners = np.stack([np.roll(nodes, (-y, -x), (0, 1))
                        for y, x in ((0, 0), (0, 1), (1, 1), (1, 0))], axis=-1)
    dofs = (2 * corners[..., None] + np.arange(2, dtype=np.int32)).reshape(-1, 8)
    sx = np.array([-1, 1, 1, -1])
    sy = np.array([-1, -1, 1, 1])
    b = np.zeros((4, 3, 8))
    for q, (eta, xi) in enumerate(product((-1 / np.sqrt(3), 1 / np.sqrt(3)), repeat=2)):
        dx, dy = sx * (1 + sy * eta) / 2, sy * (1 + sx * xi) / 2
        b[q, 0, ::2], b[q, 1, 1::2] = dx, dy
        b[q, 2, ::2], b[q, 2, 1::2] = dy, dx
    d = material_matrix()
    bt_d = b.transpose(0, 2, 1) @ d
    return dofs, b, (bt_d @ b).mean(axis=0), bt_d.mean(axis=0)


def material_matrix():
    return np.array([[1, .3, 0], [.3, 1, 0], [0, 0, .35]]) / .91


def equilibrium(fraction):
    n = fraction.shape[0]
    dofs, b, ke, fe = mesh(n)
    weight = 1e-6 + (1 - 1e-6) * fraction.ravel().astype(np.float64)
    rows = np.broadcast_to(dofs[:, :, None], (n*n, 8, 8)).ravel()
    cols = np.broadcast_to(dofs[:, None, :], (n*n, 8, 8)).ravel()
    k = coo_matrix(((weight[:, None, None] * ke).ravel(), (rows, cols)),
                   shape=(2*n*n, 2*n*n)).tocsc()
    rhs = np.zeros((2*n*n, 3))
    np.add.at(rhs, dofs, -(weight - weight.mean())[:, None, None] * fe)
    # Remove the two rigid translations by fixing one periodic node.
    u = np.zeros_like(rhs)
    u[2:] = splu(k[2:, 2:], permc_spec="MMD_AT_PLUS_A").solve(rhs[2:])
    residual = float((np.linalg.norm(k @ u - rhs, axis=0) /
                      np.maximum(np.linalg.norm(rhs, axis=0), 1e-10)).max())
    if not np.isfinite(residual) or residual > 1e-5:
        raise ArithmeticError(f"Periodic Q4 equilibrium residual: {residual}")
    strain = b @ (u[dofs][:, None, :, :] - u[dofs[:, :1]][:, None, :, :]) + np.eye(3)
    return strain.reshape(1, n, n, 4, 3, 3).astype(np.float32), residual
