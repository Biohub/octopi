"""Tests for octopi.models.keras_graph (Keras full-model .h5 -> PyTorch, no TensorFlow).

The fixtures in tests/data were generated with tf_keras 2.16 from small random models (see
notes/easymode_parity/make_fixture.py) and hold the Keras output for a fixed input, so these tests
check real Keras semantics: TF 'same' padding (incl. odd sizes and strides), dilation, transposed-conv
cropping, BatchNorm with moving statistics, concatenation and activations.
"""
import io
import json
import os
import tarfile

import numpy as np
import pytest
import torch

from octopi.models.keras_graph import (
    KerasGraphNet, convert_keras_h5, read_scnm, spec_from_keras_config,
)

DATA = os.path.join(os.path.dirname(__file__), "data")


def _run(name, output_logits=False):
    spec, state = convert_keras_h5(os.path.join(DATA, f"keras_graph_{name}.h5"), output_logits=output_logits)
    model = KerasGraphNet(spec, output_logits=output_logits).eval()
    model.load_state_dict(state)
    ref = np.load(os.path.join(DATA, f"keras_graph_{name}.npz"))
    x = torch.from_numpy(np.moveaxis(ref["x"], -1, 1).copy())   # channels-last -> channels-first
    with torch.no_grad():
        y = np.moveaxis(model(x).numpy(), 1, -1)
    return y, ref["y"]


@pytest.mark.parametrize("name", ["3d", "2d", "odd"])
def test_matches_keras(name):
    y, expected = _run(name)
    assert y.shape == expected.shape
    np.testing.assert_allclose(y, expected, atol=1e-5)


def test_output_logits():
    logits, expected = _run("3d", output_logits=True)
    np.testing.assert_allclose(torch.sigmoid(torch.from_numpy(logits)).numpy(), expected, atol=1e-5)


def _config(layer):
    return {"class_name": "Functional", "config": {
        "layers": [
            {"class_name": "InputLayer", "name": "in", "inbound_nodes": [],
             "config": {"name": "in", "batch_input_shape": [None, None, None, 1]}},
            dict(layer, inbound_nodes=[[["in", 0, 0, {}]]]),
        ],
        "input_layers": [["in", 0, 0]], "output_layers": [[layer["name"], 0, 0]],
    }}


@pytest.mark.parametrize("layer", [
    {"class_name": "LSTM", "name": "x", "config": {"name": "x"}},
    {"class_name": "Conv2D", "name": "x", "config": {"name": "x", "filters": 1, "kernel_size": 3,
                                                     "activation": "gelu"}},
    {"class_name": "Conv2D", "name": "x", "config": {"name": "x", "filters": 1, "kernel_size": 3,
                                                     "data_format": "channels_first"}},
])
def test_rejects_unsupported(layer):
    with pytest.raises(ValueError):
        spec_from_keras_config(json.dumps(_config(layer)))


def _tar(path, members):
    with tarfile.open(path, "w") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


def test_read_scnm(tmp_path):
    scnm = tmp_path / "m.scnm"
    _tar(scnm, {"membrane_weights.h5": b"h5bytes", "membrane_metadata.json": b'{"apix": 10.0}'})
    out = tmp_path / "out"
    out.mkdir()
    h5_path, meta = read_scnm(str(scnm), str(out))
    assert meta == {"apix": 10.0}
    assert open(h5_path, "rb").read() == b"h5bytes"
    assert os.path.dirname(h5_path) == str(out)


def test_read_scnm_ignores_path_traversal(tmp_path):
    scnm = tmp_path / "evil.scnm"
    _tar(scnm, {"../../evil_weights.h5": b"x", "evil_metadata.json": b"{}"})
    out = tmp_path / "out"
    out.mkdir()
    h5_path, _ = read_scnm(str(scnm), str(out))
    assert os.path.dirname(h5_path) == str(out)          # written by basename only
    assert not (tmp_path.parent / "evil_weights.h5").exists()


def test_read_scnm_rejects_other_archives(tmp_path):
    scnm = tmp_path / "x.scnm"
    _tar(scnm, {"readme.txt": b"hi"})
    with pytest.raises(ValueError):
        read_scnm(str(scnm), str(tmp_path))
