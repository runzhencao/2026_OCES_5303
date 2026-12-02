"""Periodic density optimization for the OCES lattice benchmark."""


def select_device(requested=None):
    import torch

    if requested is not None:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
