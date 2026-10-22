"""Contexte numérique explicite et local."""
from contextlib import contextmanager, nullcontext


@contextmanager
def inference_context(device: str, precision: str):
    import torch
    if precision not in ("float32", "bfloat16"):
        raise ValueError("precision doit être float32 ou bfloat16.")
    if precision == "bfloat16":
        if not device.startswith("cuda") or not torch.cuda.is_bf16_supported():
            raise RuntimeError("bfloat16 demandé sans GPU CUDA compatible.")
        autocast = torch.autocast("cuda", dtype=torch.bfloat16)
    else:
        # Désactive aussi un éventuel contexte ambiant.
        autocast = torch.autocast("cuda", enabled=False) if device.startswith("cuda") else nullcontext()
    with torch.inference_mode(), autocast:
        yield
