import cupy as mx


def engineering(c):
    import cupy as mx

    (a, b, h) = c[0]
    (_, d, e) = c[1]
    (_, _, f) = c[2]
    det = a * (d * f - e * e) - b * (b * f - h * e) + h * (b * e - h * d)
    return det / mx.stack([d * f - e * e, a * f - h * h, a * d - b * b])
