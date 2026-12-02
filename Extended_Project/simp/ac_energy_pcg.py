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

    def iterate(u, r, p, rz, mod, diag, scale):
        Ap = apply(p, mod)
        active = dot(r, r) > (scale * 5e-07) ** 2
        denom = dot(p, Ap)
        alpha = mx.where(active, rz, 0.0) / mx.where(active, denom, 1.0)
        u = u + alpha * p
        r = r - alpha * Ap
        r = r - mx.mean(r, axis=(1, 2), keepdims=True)
        z = r / diag
        next_rz = dot(r, z)
        beta = mx.where(active, next_rz, 0.0) / mx.where(active, rz, 1.0)
        new_p = z + beta * p
        return (u, r, new_p - mx.mean(new_p, axis=(1, 2), keepdims=True), next_rz)

    u = mx.zeros_like(rhs)
    spectrum = mx.fft.fft2(u, axes=(1, 2)) if spectral_displacement else None
    r = rhs
    p = r / diag
    rz = dot(r, p)
    iterations = 0
    previous_restart = None
    while True:
        for _ in range(8):
            (u, r, p, rz) = iterate(u, r, p, rz, mod, diag, scale)
            iterations += 1
        recurrent = mx.max(mx.sqrt(dot(r, r)) / scale).item()
        if iterations in (8, 16, 24) or iterations % 256 == 0:
            print("PCG", iterations, (mx.sqrt(dot(r, r)) / scale).reshape(-1, 3).tolist(), flush=True)
        if recurrent <= 2e-06:
            if spectral_displacement:
                spectrum = spectrum + mx.fft.fft2(u, axes=(1, 2))
                local = periodic_gradient_from_spectrum(spectrum)
                r = rhs - scatter(mod * mm(ke, local))
                u = mx.zeros_like(rhs)
            else:
                r = rhs - apply(u, mod)
            raw_mean = mx.mean(r, axis=(1, 2), keepdims=True)
            print(
                "true residual",
                iterations,
                (mx.sqrt(dot(r, r)) / scale).reshape(-1, 3).tolist(),
                "mean",
                raw_mean.reshape(-1, 6).tolist(),
                flush=True,
            )
            actual = mx.max(mx.sqrt(dot(r, r)) / scale).item()
            if actual <= 1e-05:
                break
            if previous_restart is not None and actual >= previous_restart * 0.99:
                raise ArithmeticError(f"FP32 residual stagnated: {actual}")
            previous_restart = actual
            r = r - mx.mean(r, axis=(1, 2), keepdims=True)
            p = r / diag
            rz = dot(r, p)
            p = p - mx.mean(p, axis=(1, 2), keepdims=True)
        if not mx.all(mx.isfinite(rz)).item() or iterations > 2 * fraction.shape[1] ** 2:
            raise ArithmeticError(f"Q4 linear solve failed after {iterations} iterations")
    if spectral_displacement:
        u = mx.fft.ifft2(spectrum, axes=(1, 2)).real
    else:
        local = gather(u)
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
