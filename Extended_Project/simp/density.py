"""Device-aware implementation of the original density-filtered periodic SIMP update."""
from math import ceil, hypot, isfinite

import numpy as np
import torch

from . import select_device


def filter_stencil(radius):
    offsets = range(1 - ceil(radius), ceil(radius))
    weights = [(y, x, radius - hypot(y, x)) for y in offsets for x in offsets if hypot(y, x) < radius]
    total = sum(w for _, _, w in weights)
    return tuple((y, x, w / total) for y, x, w in weights)


def periodic_filter(density, stencil):
    return sum(weight * torch.roll(density, (y, x), (0, 1)) for y, x, weight in stencil)


def energy_moduli(strain, fraction, matrix):
    weight = (1e-6 + (1 - 1e-6) * fraction)[..., None]

    def inner(a, b):
        applied = (matrix * b[..., None, :]).sum(dim=-1)
        return ((a * applied).sum(dim=-1) * weight).mean()

    values = []
    for i in range(3):
        first = strain[..., (i + 1) % 3]
        second = strain[..., (i + 2) % 3]
        first = first / inner(first, first).sqrt()
        for _ in range(2):
            second = second - first * inner(first, second)
        second = second / inner(second, second).sqrt()
        residual = strain[..., i]
        for _ in range(2):
            residual = residual - first * inner(first, residual)
            residual = residual - second * inner(second, residual)
        values.append(inner(residual, residual))
    return torch.stack(values)


def designs(initial, requirements, *, steps=96, device=None):
    device = select_device(device)
    if device.type == "cuda":
        import cupy as cp
        from .ac_energy_gcr import material_matrix, solve
        from .ac_energy_pcg import solve as solve_pcg
        matrix = torch.from_dlpack(material_matrix())
    else:
        from .periodic_q4 import equilibrium, material_matrix
        matrix = torch.as_tensor(material_matrix(), dtype=torch.float32, device=device)
    if (
        initial.shape != (100, 100)
        or initial.dtype != np.float32
        or not np.all((initial >= 0) & (initial <= 1))
    ):
        raise ValueError("SIMP requires the native N100 FP32 initial density")
    req = np.asarray(requirements, dtype=np.float32)
    if req.shape != (3,) or not np.all(np.isfinite(req) & (req > 0)) or steps < 1:
        raise ValueError("SIMP requires three positive stiffness limits and a positive step count")

    stencil = filter_stencil(2)
    required = torch.as_tensor(req, device=device)
    density = torch.as_tensor(initial, device=device)
    dual = torch.zeros_like(required)
    for step in range(1, steps + 1):
        physical = periodic_filter(density, stencil)
        fraction = (physical**3)[None]
        if device.type == "cuda":
            try:
                fields, _, residual = solve(cp.from_dlpack(fraction), spectral_displacement=True)
            except ArithmeticError as exc:
                if "stagnat" not in str(exc).lower():
                    raise
                fields, _, residual = solve_pcg(cp.from_dlpack(fraction), spectral_displacement=True)
            strain = torch.from_dlpack(fields["quadrature_strain"])
        else:
            field, residual = equilibrium(fraction[0].detach().cpu().numpy())
            strain = torch.as_tensor(field, device=device)
        if not isfinite(residual) or residual > 1e-5:
            raise ArithmeticError(f"SIMP equilibrium residual outside tolerance: {residual}")
        moduli = energy_moduli(strain, fraction, matrix)
        if not (torch.isfinite(moduli) & (moduli > 0)).all().item():
            raise ArithmeticError("SIMP continuous moduli are invalid")
        violations = 1 - moduli / required
        multipliers = (dual + 2 * violations).clamp_min(0)

        # The equilibrated strain is held constant while differentiating, as in the original.
        variable = density.detach().requires_grad_(True)
        filtered = periodic_filter(variable, stencil)
        relaxed = energy_moduli(strain, (filtered**3)[None], matrix)
        objective = filtered.mean() - (multipliers * relaxed / required).sum()
        (gradient,) = torch.autograd.grad(objective, variable)
        gradient = gradient * density.numel()
        if not torch.isfinite(gradient).all().item():
            raise ArithmeticError("SIMP density gradient is nonfinite")

        rate = step ** (-0.5)
        next_density = (density - gradient.clamp(-1, 1) * (0.12 * rate)).clamp(0, 1)
        difference = (next_density - density).abs().max().item()
        density = next_density
        dual = (dual + rate * 2 * violations).clamp_min(0)
        mask = (periodic_filter(density, stencil) >= 0.5).cpu().numpy()
        yield step, mask, {"pre_update_moduli": moduli.tolist(), "max_density_change": difference}
