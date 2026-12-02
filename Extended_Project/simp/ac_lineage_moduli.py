import cupy as mx


def energy_moduli(strain, fraction, D):
    weight = (1e-06 + (1 - 1e-06) * fraction)[..., None, None]

    def dot(a, b):
        applied = mx.sum(D * b[..., None, :], axis=-1)
        return mx.mean(mx.sum(a * applied, axis=-1) * weight[..., 0])

    values = []
    for i in range(3):
        first = strain[..., (i + 1) % 3]
        second = strain[..., (i + 2) % 3]
        first = first / mx.sqrt(dot(first, first))
        for _ in range(2):
            second = second - first * dot(first, second)
        second = second / mx.sqrt(dot(second, second))
        residual = strain[..., i]
        for _ in range(2):
            residual = residual - first * dot(first, residual)
            residual = residual - second * dot(second, residual)
        values.append(dot(residual, residual))
    return mx.stack(values)
