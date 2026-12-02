"""Q4 periodic plane-stress verification solver. Arrays use CUDA FP32."""
import cupy as mx


def flatten_axes(a, first, last):
    return a.reshape(a.shape[:first] + (-1,) + a.shape[last + 1 :])


from itertools import product
from math import sqrt

CORNERS = ((0, 0), (0, 1), (1, 1), (1, 0))


def mm(a, b):
    return mx.sum(a[..., :, :, None] * b[..., None, :, :], axis=-2)


def material_matrix():
    return mx.array([[1.0, 0.3, 0.0], [0.3, 1.0, 0.0], [0.0, 0.0, 0.35]], dtype=mx.float32) / 0.91


def quadrature():
    sign_x = mx.array([-1.0, 1.0, 1.0, -1.0], dtype=mx.float32)
    sign_y = mx.array([-1.0, -1.0, 1.0, 1.0], dtype=mx.float32)
    rows = []
    for eta, xi in product((-1 / sqrt(3), 1 / sqrt(3)), repeat=2):
        dx = sign_x * (1 + sign_y * eta) / 2
        dy = sign_y * (1 + sign_x * xi) / 2
        zero = mx.zeros_like(dx)

        def components(x, y):
            return mx.stack([x, y], axis=1).reshape(8)

        rows.append(mx.stack([components(dx, zero), components(zero, dy), components(dy, dx)]))
    return mx.stack(rows)


def gather(u):
    local = mx.stack([mx.roll(u, (-dy, -dx), (1, 2)) for (dy, dx) in CORNERS], axis=3)
    return flatten_axes(local - local[:, :, :, :1], 3, 4)


def scatter(loads):
    return sum(
        (
            mx.roll(loads[:, :, :, 2 * k : 2 * k + 2, :], (dy, dx), (1, 2))
            for (k, (dy, dx)) in enumerate(CORNERS)
        )
    )


def periodic_gradient_from_spectrum(spectrum):
    """Exact periodic first differences of a single FP32 Fourier displacement field."""
    n = spectrum.shape[1]
    k = mx.arange(n, dtype=mx.float32)
    k = mx.where(k <= n // 2, k, k - n)
    phase = 2 * 3.141592653589793 / n * k
    difference = -2 * mx.sin(phase / 2) ** 2 + 1j * mx.sin(phase)
    dx = mx.fft.ifft2(spectrum * difference[None, None, :, None, None], axes=(1, 2)).real
    dy = mx.fft.ifft2(spectrum * difference[None, :, None, None, None], axes=(1, 2)).real
    return flatten_axes(mx.stack([mx.zeros_like(dx), dx, dx + mx.roll(dy, -1, 2), dy], axis=3), 3, 4)


def solve(fraction, *, spectral_displacement=False):
    D = material_matrix()
    B = quadrature()
    BT = mx.swapaxes(B, -1, -2)
    ke = mx.mean(mm(mm(BT, D), B), axis=0)
    fe = mx.mean(mm(BT, D), axis=0)
    mod = 1e-06 + (1 - 1e-06) * fraction[..., None, None]
    rhs = -sum(
        (
            (mx.roll(mod, (dy, dx), (1, 2)) - mod) * fe[2 * k : 2 * k + 2]
            for (k, (dy, dx)) in enumerate(CORNERS)
        )
    )
    rhs = rhs - mx.mean(rhs, axis=(1, 2), keepdims=True)
    diag = scatter(mod * mx.diag(ke)[:, None])
    scale = mx.sqrt(mx.sum(rhs * rhs, axis=(1, 2, 3), keepdims=True))
    scale = mx.maximum(scale, 1e-10)

    def dot(x, y):
        return mx.sum(x * y, axis=(1, 2, 3), keepdims=True)

    def apply(u, mod):
        return scatter(mod * mm(ke, gather(u)))

    from .oblique30_q4_gcr import equilibrium

    (u, local, iterations, actual) = equilibrium(rhs, mod, ke, gather, scatter, mm, apply, scale, 1e-05)
    u = u - mx.mean(u, axis=(1, 2), keepdims=True)
    strain = mm(B, local[..., None, :, :]) + mx.eye(3, dtype=mx.float32)
    stress = mod[..., None, :, :] * mm(D, strain)
    energy = mm(mx.swapaxes(strain, -1, -2), stress)
    C = mx.mean(energy, axis=(1, 2, 3))
    avg_stress = mx.mean(stress, axis=(1, 2, 3))
    fields = dict(
        quadrature_strain=strain,
        C=C,
        avg_stress=avg_stress,
        fluctuation=u / fraction.shape[1],
        strain=mx.mean(strain, axis=3),
        stress=mx.mean(stress, axis=3),
        energy=mx.mean(mx.diagonal(energy, axis1=-2, axis2=-1), axis=3) * 0.5,
    )
    return (fields, iterations, actual)
