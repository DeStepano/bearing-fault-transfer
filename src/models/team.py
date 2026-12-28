"""Adapter and differentiable MantisPlus forward for Uliana's residual channel head."""
import torch
from torch import nn
from safetensors.torch import load_file


def load_plus(path, device):
    from mantis.architecture import MantisV1
    enc = MantisV1(device=device)
    state = load_file(str(path))
    for key, buf in enc.named_buffers():
        if key.endswith(".scales"):
            state.setdefault(key,buf)
    enc.load_state_dict(state, strict=True)
    # Select the combined representation after loading the original 256-d projection.
    enc.return_transf_layer = 2
    enc.output_token = "combined"
    return enc.to(device).eval().requires_grad_(False)


def features_plus(enc, x, adapter=None):
    penalty = 0.
    if adapter is not None:
        x,gains = adapter(x,return_gains=True)
        penalty = gains.log().square().mean()
    z = enc(x.reshape(-1,1,512)).reshape(*x.shape[:2],-1)
    return z,penalty


def scaled(z, mean, scale):
    return (z-mean)/scale
