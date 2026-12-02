import numpy as np

from . import select_device


def solve(mask, strain_file=None, *, device=None):
    import torch
    device = select_device(device)
    if device.type != "cuda":
        from .density import energy_moduli
        from .periodic_q4 import equilibrium, material_matrix

        refined = np.repeat(np.repeat(mask, 2, axis=0), 2, axis=1).astype(np.float32)
        strain, residual = equilibrium(refined)
        if strain_file is not None:
            np.savez_compressed(strain_file, strain=strain)
        moduli = energy_moduli(torch.as_tensor(strain, device=device),
                               torch.as_tensor(refined[None], device=device),
                               torch.as_tensor(material_matrix(), dtype=torch.float32, device=device))
        if not (torch.isfinite(moduli) & (moduli > 0)).all().item():
            raise ArithmeticError("Periodic Q4 binary moduli are invalid")
        return dict(moduli=moduli.tolist(), residual=residual)


    import cupy as cp
    from .ac_energy_gcr import solve as gcr, material_matrix
    from .ac_energy_pcg import solve as pcg
    from .ac_lineage_moduli import energy_moduli
    from .mechanics import engineering

    f = cp.asarray(np.repeat(np.repeat(mask, 2, axis=0), 2, axis=1)[None], dtype=cp.float32)
    method = "gcr"
    try:
        fields, iterations, residual = gcr(f, spectral_displacement=True)
    except ArithmeticError as exc:
        if "stagnat" not in str(exc).lower():
            raise
        method = "spectral_pcg"
        fields, iterations, residual = pcg(f, spectral_displacement=True)
    strain = fields.pop("quadrature_strain")
    if strain_file is not None:
        np.savez_compressed(strain_file, strain=cp.asnumpy(strain))
    m = energy_moduli(strain, f, material_matrix())
    if any(v.dtype != cp.float32 or not cp.isfinite(v).all().item() for v in [*fields.values(), m]):
        raise ArithmeticError("Q4 fields or moduli are nonfinite or outside FP32")
    if not np.isfinite(residual) or residual > 1e-5 or not (m > 0).all().item():
        raise ArithmeticError("Q4 residual or released moduli invalid")
    c = fields["C"][0]
    legacy = engineering(c)
    difference = (cp.linalg.norm(c - fields["avg_stress"][0]) / cp.linalg.norm(c)).item()
    return dict(
        grid=200,
        C=c.tolist(),
        moduli=m.tolist(),
        iterations=iterations,
        residual=residual,
        solve_method=method,
        backend="cupy_cuda",
        energy_stress_difference=difference,
        legacy_cofactor_moduli=[v if np.isfinite(v) else None for v in legacy.tolist()],
        moduli_readout="quadrature energy projected against the other two loads",
    )
