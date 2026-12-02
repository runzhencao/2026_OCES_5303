"""Restarted right-preconditioned GCR for the original periodic Q4 equation.

Each load has its own orthogonalization and step. Compatible displacement
gradients from each restart are retained to reassemble the equilibrium defect.
"""
import cupy as mx


def rsqrt(a):
    return mx.reciprocal(mx.sqrt(a))


from .oblique30_q4_multigrid import make_cycle


def equilibrium(rhs, mod, ke, gather, scatter, multiply, apply, scale, tolerance):
    cycle = make_cycle(mod, ke, scatter, apply)

    def dot(a, b):
        return mx.sum(a * b, axis=(1, 2, 3), keepdims=True)

    def subtract(z, v, zk, vk):
        beta = dot(vk, v)
        return (z - beta * zk, v - beta * vk)

    def update(r, displacement, z, v):
        inv = rsqrt(mx.maximum(dot(v, v), 1e-30))
        (z, v) = (z * inv, v * inv)
        alpha = dot(v, r)
        return (r - alpha * v, displacement + alpha * z, z, v)

    def relative(r):
        return mx.sqrt(dot(r, r)) / scale

    u = mx.zeros_like(rhs)
    local = gather(u)
    r = rhs
    previous = 1.0
    stale = 0
    it = 0
    while True:
        basis = []
        correction = mx.zeros_like(rhs)
        for _ in range(12):
            z = cycle(r - mx.mean(r, axis=(1, 2), keepdims=True))
            v = apply(z, mod)
            for zk, vk in basis:
                (z, v) = subtract(z, v, zk, vk)
            (r, correction, z, v) = update(r, correction, z, v)
            basis.append((z, v))
            it += 1
            if mx.max(relative(r)).item() <= tolerance * 0.8:
                break
        del basis
        u = u + correction
        local = local + gather(correction)
        r = rhs - scatter(mod * multiply(ke, local))
        actuals = relative(r)
        print(
            "true residual",
            it,
            actuals.reshape(-1, 3).tolist(),
            "mean",
            mx.mean(r, axis=(1, 2), keepdims=True).reshape(-1, 6).tolist(),
            flush=True,
        )
        actual = mx.max(actuals).item()
        if actual <= tolerance:
            return (u, local, it, actual)
        if not mx.all(mx.isfinite(actuals)).item():
            raise ArithmeticError("Nonfinite recomputed equilibrium residual")
        stale = stale + 1 if actual >= previous * 0.9995 else 0
        if stale >= 8:
            raise ArithmeticError(f"Restarted GCR stagnated at true residual {actual}")
        previous = actual
