"""Tests for running easymode networks in octopi (no network access, no TensorFlow).

Numerical parity with the original Keras model was checked separately against TensorFlow in
float64 (max abs difference ~1e-12; the float32 PyTorch port is within ~1e-5 of that).
"""
import h5py
import numpy as np
import pytest
import torch

from octopi.models.EasymodeUNet import EASYMODE_ARCHS, EasymodeUNet, myEasymodeUNet
from octopi.models.easymode_convert import convert_h5
from octopi.utils import easymode_hub

REGISTRY = {
    "ribosome": {"default": "sv3-3d", "models": {
        "sv2-3d": {"weights": "models/ribosome_sv2-3d.scnm", "timestamp": "1"},
        "sv3-3d": {"weights": "models/ribosome_sv3-3d.h5", "timestamp": "2", "apix": 10.0,
                   "arch": "unet-membrain-groupnorm"},
    }},
    "atp_synthase": {"default": "sv2-3d", "models": {
        "sv2-3d": {"weights": "models/atp_synthase_sv2-3d.scnm", "timestamp": "1"},
    }},
}


def test_select_default_and_pinned_version():
    assert easymode_hub.select_entry(REGISTRY, "ribosome")[:2] == ("ribosome", "sv3-3d")
    assert easymode_hub.select_entry(REGISTRY, "ribosome/sv3-3d")[:2] == ("ribosome", "sv3-3d")
    assert easymode_hub.supported_features(REGISTRY) == ["ribosome"]


@pytest.mark.parametrize("spec", ["atp-synthase", "ribosome/sv2-3d", "ribosome/nope", "foo"])
def test_select_rejects_unsupported(spec):
    with pytest.raises(ValueError):
        easymode_hub.select_entry(REGISTRY, spec)


def test_config_label_is_copick_safe():
    _, tag, entry = easymode_hub.select_entry(REGISTRY, "ribosome")
    cfg = easymode_hub._model_config("atp_synthase", tag, entry)
    assert cfg["labels"] == {"atp-synthase": 1}
    assert cfg["model"]["dim_in"] % 32 == 0


def _write_keras_h5(path, model):
    """Write model's parameters in easymode's Keras-2 weights-only .h5 layout."""
    blocks = [(f"encoder_{i}", m) for i, m in enumerate(model.encoders)]
    blocks += [(f"decoder_{i}", m) for i, m in enumerate(model.decoders)]
    blocks.append(("output", model.head))
    with h5py.File(path, "w") as f:
        f.attrs["layer_names"] = np.array([n.encode() for n, _ in blocks])
        for name, module in blocks:
            g = f.create_group(name)
            names = []
            for j, (_, p) in enumerate(module.named_parameters()):
                v = p.detach().numpy()
                if v.ndim == 5:
                    v = np.transpose(v, (2, 3, 4, 1, 0))  # torch -> Keras kernel layout
                kname = f"u_net/{name}/w{j}:0"
                g.create_dataset(kname, data=v)
                names.append(kname.encode())
            g.attrs["weight_names"] = np.array(names)


def test_convert_roundtrip(tmp_path):
    torch.manual_seed(0)
    src = EasymodeUNet(**EASYMODE_ARCHS["unet-easymode"]).eval()
    path = tmp_path / "w.h5"
    _write_keras_h5(path, src)

    dst = myEasymodeUNet().build_model({"easymode_arch": "unet-easymode", "num_classes": 2}).eval()
    dst.load_state_dict(convert_h5(str(path), dst))

    x = torch.randn(1, 1, 32, 32, 32)
    with torch.no_grad():
        out = dst(x)
        assert torch.allclose(out, src(x))
    assert out.shape == (1, 2, 32, 32, 32)
    # softmax over [0, z] reproduces sigmoid(z)
    assert torch.allclose(torch.softmax(out, 1)[:, 1:], dst.foreground_probability(x), atol=1e-6)


def test_convert_rejects_wrong_arch(tmp_path):
    path = tmp_path / "w.h5"
    _write_keras_h5(path, EasymodeUNet(**EASYMODE_ARCHS["unet-easymode"]))
    bigger = EasymodeUNet(**EASYMODE_ARCHS["unet-membrain-groupnorm-lite"])
    with pytest.raises(ValueError):
        convert_h5(str(path), bigger)
