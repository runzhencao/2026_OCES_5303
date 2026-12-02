"""Symmetric geometric V-cycle for the periodic Q4 displacement equations.

Only the CG preconditioner uses the restricted element moduli. The residual
and all published fields use the original fine-grid variational operator.
"""
import cupy as mx


def flatten_axes(a, first, last):
    return a.reshape(a.shape[:first] + (-1,) + a.shape[last + 1 :])


def prolong(v):
    """Periodic bilinear nodal interpolation."""
    x = (v + mx.roll(v, -1, 2)) * 0.5
    rows = flatten_axes(mx.stack((v, x), axis=3), 2, 3)
    y = (rows + mx.roll(rows, -1, 1)) * 0.5
    return flatten_axes(mx.stack((rows, y), axis=2), 1, 2)


def restrict(v):
    """Transpose of nodal interpolation, including the periodic seam."""
    lines = v[:, :, ::2] + (v[:, :, 1::2] + mx.roll(v[:, :, 1::2], 1, 2)) * 0.5
    return lines[:, ::2] + (lines[:, 1::2] + mx.roll(lines[:, 1::2], 1, 1)) * 0.5


def make_cycle(mod, ke, scatter, apply):
    materials = [mod]
    while materials[-1].shape[1] % 2 == 0:
        prev = materials[-1]
        size = prev.shape[1] // 2
        materials.append(prev.reshape(1, size, 2, size, 2, 1, 1).mean(axis=(2, 4)))
    weights = [0.45 / scatter(m * mx.diag(ke)[:, None]) for m in materials]

    def visit(i, rhs):
        w = weights[i]
        z = rhs * w
        if i + 1 == len(materials):
            for _ in range(11):
                z = z + w * (rhs - apply(z, materials[i]))
            return z
        residual = rhs - apply(z, materials[i])
        coarse = restrict(residual)
        z = z + prolong(visit(i + 1, coarse))
        return z + w * (rhs - apply(z, materials[i]))

    def precondition(rhs):
        z = visit(0, rhs)
        return z - mx.mean(z, axis=(1, 2), keepdims=True)

    return precondition
