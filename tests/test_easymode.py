"""Tests for running easymode networks in octopi (no network access, no TensorFlow).

Numerical parity with the original Keras model was checked separately against TensorFlow in
float64 (max abs difference ~1e-12; the float32 PyTorch port is within ~1e-5 of that).
"""
import io
import json
import os
import shutil
import tarfile

import h5py
import numpy as np
import pytest
import torch
from monai.transforms import NormalizeIntensity

from octopi.models import common
from octopi.models.EasymodeUNet import EASYMODE_ARCHS, EasymodeUNet, myEasymodeUNet
from octopi.models.easymode_convert import convert_h5
from octopi.models.keras_graph import convert_keras_h5
from octopi.pytorch import inference, slab_inference
from octopi.utils import easymode_hub
from octopi.utils import io as octopi_io

DATA = os.path.join(os.path.dirname(__file__), "data")

REGISTRY = {
    "ribosome": {"default": "sv3-3d", "models": {
        "sv2-3d": {"weights": "models/ribosome_sv2-3d.scnm", "timestamp": "1"},
        "sv3-3d": {"weights": "models/ribosome_sv3-3d.h5", "timestamp": "2", "apix": 10.0,
                   "arch": "unet-membrain-groupnorm"},
    }},
    "atp_synthase": {"default": "sv2-3d", "models": {
        "sv2-3d": {"weights": "models/atp_synthase_sv2-3d.scnm", "timestamp": "1"},
    }},
    # easymode's default is the .scnm here, but the native 3D .h5 still wins
    "tric": {"default": "sv2-3d", "models": {
        "sv2-3d": {"weights": "models/tric_sv2-3d.scnm", "timestamp": "3"},
        "sv3-3d": {"weights": "models/tric_sv3-3d.h5", "timestamp": "2"},
    }},
    "nucleus": {"default": "sv2-2.5d", "models": {
        "sv2-2.5d": {"weights": "models/nucleus_sv2-2.5d.scnm", "timestamp": "1"},
    }},
}


@pytest.mark.parametrize("spec, expected", [
    ("ribosome", ("ribosome", "sv3-3d")),
    ("ribosome/sv3-3d", ("ribosome", "sv3-3d")),
    ("ribosome/sv2-3d", ("ribosome", "sv2-3d")),
    ("atp-synthase", ("atp_synthase", "sv2-3d")),
    ("tric", ("tric", "sv3-3d")),
])
def test_select_default_and_pinned_version(spec, expected):
    assert easymode_hub.select_entry(REGISTRY, spec)[:2] == expected


def test_supported_features():
    assert easymode_hub.supported_features(REGISTRY) == ["atp_synthase", "ribosome", "tric"]


@pytest.mark.parametrize("spec", ["ribosome/nope", "foo"])
def test_select_rejects_unknown(spec):
    with pytest.raises(ValueError):
        easymode_hub.select_entry(REGISTRY, spec)


def test_select_rejects_2p5d_for_now():
    with pytest.raises(ValueError, match="2.5D network, which octopi does not support yet"):
        easymode_hub.select_entry(REGISTRY, "nucleus")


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


# An Ais .scnm built from a small tf_keras slab network (tests/data, see test_keras_graph.py).
SCNM_METADATA = {"title": "membrane", "arch": "ezm-3d", "apix": 20.0, "model_depth": 8, "z_jitter": 8,
                 "tta": 1, "threshold": 0.5, "normalization": "global_mad", "box_size": 160}
SCNM_REGISTRY = {"membrane": {"default": "sv2-3d", "models": {
    "sv2-3d": {"weights": "models/membrane_sv2-3d.scnm", "timestamp": "1"},
}}}


@pytest.fixture
def fake_hub(tmp_path, monkeypatch):
    """Serve a fake .scnm instead of downloading; returns the list of requested files."""
    scnm = tmp_path / "src.scnm"
    meta = json.dumps(SCNM_METADATA).encode()
    with tarfile.open(scnm, "w") as tar:
        tar.add(os.path.join(DATA, "keras_graph_3d.h5"), arcname="membrane_weights.h5")
        info = tarfile.TarInfo("membrane_metadata.json")
        info.size = len(meta)
        tar.addfile(info, io.BytesIO(meta))

    calls = []

    def download(repo_id, filename, local_dir):
        calls.append(filename)
        dst = os.path.join(local_dir, filename)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy(scnm, dst)
        return dst

    monkeypatch.setattr(easymode_hub, "hf_hub_download", download)
    return calls


@pytest.fixture
def slab_model(tmp_path, fake_hub):
    cache = tmp_path / "cache"
    cache.mkdir()
    registry = json.loads(json.dumps(SCNM_REGISTRY))
    weights, config = easymode_hub.resolve_easymode("membrane", str(cache), registry)
    return weights, config, cache, registry


def test_resolve_scnm(slab_model, fake_hub):
    weights, config_path, cache, registry = slab_model
    cfg = octopi_io.load_yaml(config_path)
    m = cfg["model"]
    assert (m["architecture"], m["inference"], m["num_classes"]) == ("KerasGraphNet", "slab-3d", 2)
    assert (m["apix"], m["voxel_size"], m["model_depth"], m["z_jitter"], m["tta"], m["threshold"]) == \
        (20.0, 10.0, 8, 8, 1, 0.5)
    assert cfg["labels"] == {"membrane": 1}

    # the YAML round-trip keeps the layer spec, and the cached weights reproduce Keras
    graph, _ = convert_keras_h5(os.path.join(DATA, "keras_graph_3d.h5"))
    assert m["graph"] == graph
    model = common.get_model(m["architecture"]).build_model(m).eval()
    model.load_state_dict(torch.load(weights))
    ref = np.load(os.path.join(DATA, "keras_graph_3d.npz"))
    with torch.no_grad():
        y = model(torch.from_numpy(np.moveaxis(ref["x"], -1, 1).copy())).numpy()
    np.testing.assert_allclose(np.moveaxis(y, 1, -1), ref["y"], atol=1e-5)

    # only the converted copy is kept
    files = sorted(os.path.relpath(os.path.join(d, f), cache) for d, _, fs in os.walk(cache) for f in fs)
    assert files == [os.path.join("easymode", "membrane", "sv2-3d", f) for f in ("config.yaml", "weights.pth")]

    # cached until the registry has a newer version
    easymode_hub.resolve_easymode("membrane", str(cache), registry)
    assert len(fake_hub) == 1
    registry["membrane"]["models"]["sv2-3d"]["timestamp"] = "2"
    easymode_hub.resolve_easymode("membrane", str(cache), registry)
    assert len(fake_hub) == 2


@pytest.mark.parametrize("fixture, metadata", [
    ("keras_graph_3d", dict(SCNM_METADATA, arch="ezm-2d")),
    ("keras_graph_3d", dict(SCNM_METADATA, normalization=None)),
    ("keras_graph_2d", SCNM_METADATA),
])
def test_slab_config_rejects_other_networks(fixture, metadata):
    graph, _ = convert_keras_h5(os.path.join(DATA, f"{fixture}.h5"))
    with pytest.raises(ValueError, match="octopi cannot run"):
        easymode_hub._slab_model_config("membrane", "sv2-3d", {"weights": "x.scnm"}, metadata, graph)


@pytest.fixture
def cpu_predictor(monkeypatch):
    """Build Predictors on the CPU: they normally require CUDA and a copick project."""
    monkeypatch.setattr(inference.torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(inference.copick, "from_file", lambda path: None)
    return lambda config, weights, **kw: inference.Predictor("copick.json", config, weights,
                                                             device=torch.device("cpu"), **kw)


@pytest.fixture
def unet_model(tmp_path):
    model_cfg = {"architecture": "Unet", "num_classes": 2, "dim_in": 32, "channels": [4, 8, 8],
                 "strides": [2, 1], "num_res_units": 1, "dropout": 0.0}
    weights = tmp_path / "unet.pth"
    torch.save(common.get_model("Unet").build_model(model_cfg).state_dict(), weights)
    config = tmp_path / "unet.yaml"
    octopi_io.save_parameters_yaml({"model": model_cfg, "labels": {"a": 1}}, str(config))
    return str(weights), str(config)


def test_predictor_ntta_defaults(slab_model, unet_model, cpu_predictor):
    weights, config, _, _ = slab_model
    assert cpu_predictor(config, weights).ntta == 1             # easymode's metadata
    assert cpu_predictor(config, weights, ntta=3).ntta == 3     # an explicit --ntta wins
    assert cpu_predictor(unet_model[1], unet_model[0]).ntta == 4


def test_predictor_rejects_slab_ensembles(slab_model, unet_model, cpu_predictor):
    weights, config, _, _ = slab_model
    with pytest.raises(ValueError, match="cannot be ensembled"):
        cpu_predictor([config, unet_model[1]], [weights, unet_model[0]])


def test_predictor_slab_predict(slab_model, cpu_predictor):
    weights, config, _, _ = slab_model
    predictor = cpu_predictor(config, weights)
    vol = np.random.default_rng(0).standard_normal((10, 40, 48)).astype(np.float32) * 5 + 100
    with pytest.raises(ValueError, match="voxel_size"):
        predictor.predict(vol)
    mask = predictor.predict(vol, voxel_size=10.0)

    loader_input = NormalizeIntensity()(torch.from_numpy(vol)).numpy()
    prob = slab_inference.predict_slab_3d(predictor.model, loader_input, 10.0, 20.0, 8, 8)
    assert mask.shape == vol.shape
    assert np.array_equal(mask, prob > 0.5)
