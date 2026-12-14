"""Convert easymode Keras weight files (.h5) into an ``EasymodeUNet`` PyTorch state dict.

Reads the HDF5 file directly with h5py: TensorFlow is not needed.

easymode writes weights-only .h5 files in the Keras 2 layout: one HDF5 group per top-level layer
(``encoder_0`` ... ``decoder_k``, ``output``), each with a ``weight_names`` attribute listing its
tensors in creation order. The Keras auto-generated names (``conv3d_17``, ``group_normalization_33``)
are not stable across models, but the per-block creation order is, and it matches the registration
order of the corresponding PyTorch submodule's parameters. So each block is mapped positionally,
with a shape check on every tensor.
"""
from typing import Dict

import numpy as np
import torch

from octopi.models.EasymodeUNet import EasymodeUNet


def _decode(names):
    return [n.decode("utf8") if isinstance(n, bytes) else str(n) for n in names]


def _keras_to_torch(name: str, value: np.ndarray, torch_shape: torch.Size) -> torch.Tensor:
    if value.ndim == 5:
        # Conv3D kernel (kz, ky, kx, in, out)          -> torch Conv3d (out, in, kz, ky, kx)
        # Conv3DTranspose kernel (kz, ky, kx, out, in) -> torch ConvTranspose3d (in, out, kz, ky, kx)
        # Both are the same axis permutation.
        value = np.transpose(value, (4, 3, 0, 1, 2))
    t = torch.from_numpy(np.ascontiguousarray(value, dtype=np.float32))
    if t.shape != torch_shape:
        raise ValueError(f"Shape mismatch for {name}: Keras {tuple(t.shape)} vs PyTorch {tuple(torch_shape)}")
    return t


def convert_h5(h5_path: str, model: EasymodeUNet) -> Dict[str, torch.Tensor]:
    """Return a state dict for ``model`` populated from the easymode .h5 at ``h5_path``."""
    import h5py

    blocks = [(f"encoders.{i}", f"encoder_{i}", m) for i, m in enumerate(model.encoders)]
    blocks += [(f"decoders.{i}", f"decoder_{i}", m) for i, m in enumerate(model.decoders)]
    blocks.append(("head", "output", model.head))

    state = {}
    with h5py.File(h5_path, "r") as f:
        layer_names = set(_decode(f.attrs.get("layer_names", list(f.keys()))))
        expected = {keras for _, keras, _ in blocks}
        if layer_names - {"top_level_model_weights"} != expected:
            raise ValueError(
                f"{h5_path} does not match this architecture: file has layers "
                f"{sorted(layer_names)}, model expects {sorted(expected)}."
            )
        for prefix, keras_name, module in blocks:
            group = f[keras_name]
            keras_weights = _decode(group.attrs["weight_names"])
            torch_params = list(module.named_parameters())
            if len(keras_weights) != len(torch_params):
                raise ValueError(
                    f"Block {keras_name}: {len(keras_weights)} Keras tensors vs "
                    f"{len(torch_params)} PyTorch parameters."
                )
            for kname, (pname, param) in zip(keras_weights, torch_params):
                state[f"{prefix}.{pname}"] = _keras_to_torch(kname, group[kname][()], param.shape)

    missing = set(model.state_dict()) - set(state)
    if missing:
        raise ValueError(f"Conversion left parameters unset: {sorted(missing)}")
    return state
