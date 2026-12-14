"""Tests for running easymode networks in octopi (no network access, no TensorFlow, no GPU).

Numerical parity with the original Keras models was checked separately against TensorFlow (see
the PR description); these tests pin down the pieces that parity depends on: weight layout
conversion, Keras layer semantics, window tiling, test-time augmentation inverses, the multi-label
merge and the voxel-size rule.
"""
import io
import json
import tarfile

import h5py
import numpy as np
import pytest
import torch

from octopi.models.EasymodeAis import EasymodeAisNet, KerasGraphNet, convert_scnm, convert_scnm_h5, myEasymodeAis, parse_keras_graph
from octopi.models.EasymodeUNet import EASYMODE_ARCHS, EasymodeUNet, myEasymodeUNet
from octopi.models.easymode_convert import convert_h5
from octopi.pytorch import tiled
from octopi.utils import easymode_hub

REGISTRY = {
    "ribosome": {"default": "sv3-3d", "models": {
        "sv2-3d": {"weights": "models/ribosome_sv2-3d.scnm", "timestamp": "1"},
        "sv3-3d": {"weights": "models/ribosome_sv3-3d.h5", "timestamp": "2", "apix": 10.0,
                   "arch": "unet-membrain-groupnorm", "normalization": "global_mad"},
    }},
    "atp_synthase": {"default": "sv2-3d", "models": {
        "sv2-3d": {"weights": "models/atp_synthase_sv2-3d.scnm", "timestamp": "1"},
    }},
    "future": {"default": "v9", "models": {"v9": {"weights": "models/future_v9.onnx"}}},
}


# --- registry / feature selection -------------------------------------------------------------

def test_select_default_and_pinned_version():
    assert easymode_hub.select_entry(REGISTRY, "ribosome")[:2] == ("ribosome", "sv3-3d")
    assert easymode_hub.select_entry(REGISTRY, "ribosome/sv3-3d")[:2] == ("ribosome", "sv3-3d")
    assert easymode_hub.select_entry(REGISTRY, "ribosome/sv2-3d")[:2] == ("ribosome", "sv2-3d")
    # copick-style name for an .scnm-only feature
    assert easymode_hub.select_entry(REGISTRY, "atp-synthase")[:2] == ("atp_synthase", "sv2-3d")
    assert easymode_hub.supported_features(REGISTRY) == ["atp_synthase", "ribosome"]


@pytest.mark.parametrize("spec", ["future", "ribosome/nope", "foo"])
def test_select_rejects_unsupported(spec):
    with pytest.raises(ValueError):
        easymode_hub.select_entry(REGISTRY, spec)


def test_h5_config():
    _, tag, entry = easymode_hub.select_entry(REGISTRY, "ribosome")
    cfg = easymode_hub._model_config("ribosome", tag, entry)
    m = cfg["model"]
    assert cfg["labels"] == {"ribosome": 1}
    assert m["normalization"] == "global_mad" and m["tta"] == "easymode-3d" and m["ntta"] == 2
    # easymode's tiles: 160x256x256, 32 voxels discarded per side
    assert m["window"]["roi"] == [160, 256, 256] and m["window"]["margin_lo"] == [32, 32, 32]


def _graph_25d(depth=4, filters=3):
    """A small Keras functional config with every layer type the runner supports (2D)."""
    def conv(name, inb, f, k, act, pad="same"):
        return {"class_name": "Conv2D", "name": name, "inbound_nodes": [[[inb, 0, 0, {}]]],
                "config": {"filters": f, "kernel_size": [k, k], "strides": [1, 1], "padding": pad,
                           "activation": act, "use_bias": True, "data_format": "channels_last",
                           "dilation_rate": [1, 1]}}
    layers = [
        {"class_name": "InputLayer", "name": "in", "inbound_nodes": [],
         "config": {"batch_input_shape": [1, None, None, depth]}},
        conv("c1", "in", filters, 3, "relu"),
        {"class_name": "BatchNormalization", "name": "bn", "inbound_nodes": [[["c1", 0, 0, {}]]],
         "config": {"axis": [3], "epsilon": 1e-3, "center": True, "scale": True}},
        {"class_name": "MaxPooling2D", "name": "pool", "inbound_nodes": [[["bn", 0, 0, {}]]],
         "config": {"pool_size": [2, 2], "strides": [2, 2], "padding": "valid", "data_format": "channels_last"}},
        {"class_name": "Dropout", "name": "drop", "inbound_nodes": [[["pool", 0, 0, {}]]], "config": {"rate": 0.25}},
        {"class_name": "Conv2DTranspose", "name": "up", "inbound_nodes": [[["drop", 0, 0, {}]]],
         "config": {"filters": 2, "kernel_size": [2, 2], "strides": [2, 2], "padding": "same",
                    "activation": "linear", "use_bias": True, "data_format": "channels_last"}},
        {"class_name": "Concatenate", "name": "cat", "inbound_nodes": [[["up", 0, 0, {}], ["bn", 0, 0, {}]]],
         "config": {"axis": 3}},
        conv("out", "cat", 1, 1, "sigmoid", pad="valid"),
    ]
    return {"class_name": "Functional", "config": {"layers": layers, "output_layers": [["out", 0, 0]]}}


def _write_scnm_h5(path, model_config, rng):
    """Random weights in the Keras 2 full-model .h5 layout; returns them by layer."""
    shapes = {"c1": {"kernel": (3, 3, 4, 3), "bias": (3,)},
              "bn": {"gamma": (3,), "beta": (3,), "moving_mean": (3,), "moving_variance": (3,)},
              "up": {"kernel": (2, 2, 2, 3), "bias": (2,)},
              "out": {"kernel": (1, 1, 5, 1), "bias": (1,)}}
    weights = {}
    with h5py.File(path, "w") as f:
        f.attrs["model_config"] = json.dumps(model_config)
        mw = f.create_group("model_weights")
        for layer, vars_ in shapes.items():
            g = mw.create_group(layer)
            names = []
            weights[layer] = {}
            for v, shp in vars_.items():
                val = rng.standard_normal(shp).astype(np.float32)
                if v == "moving_variance":
                    val = np.abs(val) + 0.5
                weights[layer][v] = val
                name = f"{layer}/{v}:0"
                g.create_dataset(name, data=val)
                names.append(name.encode())
            g.attrs["weight_names"] = np.array(names)
    return weights


def _keras_reference(x, w):
    """Numpy forward pass with Keras semantics (channels_last), written out explicitly."""
    def conv_same(a, k, b):  # cross-correlation, 'same' padding, odd kernel
        kh, kw, _, co = k.shape
        p = np.pad(a, ((kh // 2, kh // 2), (kw // 2, kw // 2), (0, 0)))
        out = np.zeros(a.shape[:2] + (co,), np.float64)
        for dy in range(kh):
            for dx in range(kw):
                out += p[dy:dy + a.shape[0], dx:dx + a.shape[1]] @ k[dy, dx]
        return out + b
    h = np.maximum(conv_same(x, w["c1"]["kernel"], w["c1"]["bias"]), 0)
    bn = w["bn"]
    h = (h - bn["moving_mean"]) / np.sqrt(bn["moving_variance"] + 1e-3) * bn["gamma"] + bn["beta"]
    H, W, C = h.shape
    pooled = h.reshape(H // 2, 2, W // 2, 2, C).max(axis=(1, 3))
    k = w["up"]["kernel"]  # (2, 2, out, in)
    up = np.zeros((H, W, k.shape[2]))
    for dy in range(2):
        for dx in range(2):
            up[dy::2, dx::2] = pooled @ k[dy, dx].T
    up += w["up"]["bias"]
    cat = np.concatenate([up, h], axis=-1)
    z = cat @ w["out"]["kernel"][0, 0] + w["out"]["bias"]
    return z[..., 0]  # pre-sigmoid logit


def test_scnm_graph_conversion_matches_keras_semantics(tmp_path):
    rng = np.random.default_rng(0)
    cfg = _graph_25d()
    path = tmp_path / "w.h5"
    w = _write_scnm_h5(path, cfg, rng)
    graph = parse_keras_graph(json.dumps(cfg))
    net = KerasGraphNet(graph).eval()
    net.load_state_dict(convert_scnm_h5(str(path), net))

    x = rng.standard_normal((8, 6, 4)).astype(np.float32)  # (Y, X, depth)
    with torch.no_grad():
        z = net(torch.from_numpy(x).permute(2, 0, 1)[None])[0, 0].numpy()
    np.testing.assert_allclose(z, _keras_reference(x.astype(np.float64), w), rtol=1e-4, atol=1e-4)


def test_scnm_state_dict_loads_into_model_built_from_config(tmp_path):
    """The converted weights must load into the module octopi builds from the cached config."""
    rng = np.random.default_rng(1)
    cfg = _graph_25d()
    path = tmp_path / "w.h5"
    _write_scnm_h5(path, cfg, rng)
    graph = parse_keras_graph(cfg)
    meta = {"model_depth": 4, "apix": 10.0, "normalization": "global_mad"}
    model_cfg = easymode_hub._scnm_model_config("x", "v", {"weights": "w.scnm"}, meta, graph)["model"]
    model = myEasymodeAis().build_model(model_cfg)
    state = convert_scnm(str(path), model)
    torch.save(state, tmp_path / "weights.pth")
    fresh = myEasymodeAis().build_model(model_cfg)
    fresh.load_state_dict(torch.load(tmp_path / "weights.pth"))  # strict
    x = torch.randn(1, 1, 9, 8, 8)
    with torch.no_grad():
        out = fresh.eval()(x)
    assert out.shape == (1, 2, 9, 8, 8)


def test_graph_rejects_unknown_layers():
    cfg = _graph_25d()
    cfg["config"]["layers"][2]["class_name"] = "LayerNormalization"
    with pytest.raises(ValueError):
        parse_keras_graph(cfg)


def _select_slice_graph(depth, channel):
    """2.5D graph whose output is input channel `channel` (a 1x1 conv with a one-hot kernel)."""
    cfg = {"class_name": "Functional", "config": {"output_layers": [["out", 0, 0]], "layers": [
        {"class_name": "InputLayer", "name": "in", "inbound_nodes": [], "config": {"batch_input_shape": [1, None, None, depth]}},
        {"class_name": "Conv2D", "name": "out", "inbound_nodes": [[["in", 0, 0, {}]]],
         "config": {"filters": 1, "kernel_size": [1, 1], "padding": "valid", "activation": "sigmoid", "use_bias": False}},
    ]}}
    net = EasymodeAisNet(parse_keras_graph(cfg), "2.5d", depth, [depth // 2, depth - depth // 2 - 1])
    with torch.no_grad():
        net.net.layers["out"].weight.zero_()
        net.net.layers["out"].weight[0, channel] = 1.0
    return net


@pytest.mark.parametrize("slices_per_call", [1, 3, 4, 100])  # 4: calls span two batch entries
def test_25d_slices_are_channels_centred_on_the_output_slice(slices_per_call):
    depth = 6
    lo = depth // 2
    x = torch.randn(2, 1, 11, 5, 4)
    for c in (0, lo, depth - 1):
        net = _select_slice_graph(depth, c).eval()
        net.slices_per_call = slices_per_call  # exercises the chunked loop
        with torch.no_grad():
            z = net.foreground_logit(x)
        n = 11 - depth + 1
        # output slice j (j in [lo, lo+n)) sees input slices j-lo .. j-lo+depth-1 as channels 0..depth-1
        torch.testing.assert_close(z[:, 0, lo:lo + n], x[:, 0, c:c + n])
        assert torch.all(z[:, 0, :lo] == 0) and torch.all(z[:, 0, lo + n:] == 0)


def test_strided_valid_conv_keeps_its_stride():
    cfg = {"class_name": "Functional", "config": {"output_layers": [["out", 0, 0]], "layers": [
        {"class_name": "InputLayer", "name": "in", "inbound_nodes": [], "config": {"batch_input_shape": [1, None, None, 2]}},
        {"class_name": "Conv2D", "name": "out", "inbound_nodes": [[["in", 0, 0, {}]]],
         "config": {"filters": 1, "kernel_size": [3, 3], "strides": [2, 2], "padding": "valid",
                    "activation": "sigmoid", "use_bias": False}},
    ]}}
    net = KerasGraphNet(parse_keras_graph(cfg))
    assert net.layers["out"].stride == (2, 2)
    with torch.no_grad():
        assert net(torch.randn(1, 2, 9, 7)).shape == (1, 1, 4, 3)  # Keras 'valid': (n - 3) // 2 + 1


def test_scnm_configs_window_margins():
    meta = {"model_depth": 16, "z_jitter": 8, "apix": 50.0, "normalization": "global_mad"}
    graph25 = {"input_shape": [None, None, 16], "layers": [{"type": "MaxPooling2D", "pool": [2, 2]}] * 4}
    graph3 = {"input_shape": [None, None, 16, 1], "layers": [{"type": "MaxPooling3D", "pool": [2, 2, 2]}] * 4}
    entry = {"weights": "models/x.scnm", "timestamp": "1"}
    c25 = easymode_hub._scnm_model_config("cytoplasm", "sv2", entry, meta, graph25)["model"]
    c3 = easymode_hub._scnm_model_config("membrane", "sv2", entry, dict(meta, apix=10.0), graph3)["model"]
    # 2.5D: slice j is predicted from j-8 .. j+7
    assert c25["layout"] == "2.5d" and c25["window"]["margin_lo"][0] == 8 and c25["window"]["margin_hi"][0] == 7
    assert c25["processing_voxel_size_xy"] == 50.0 and c25["voxel_size"] == 10.0 and c25["tta"] == "ais"
    # slab: depth 16, z_jitter 8 -> central 8 slices used, 4 discarded per side
    assert c3["layout"] == "slab" and c3["window"]["roi"][0] == 16 and c3["window"]["fixed"][0]
    assert (c3["window"]["margin_lo"][0], c3["window"]["margin_hi"][0]) == (4, 4)
    assert c3["window"]["multiple"][1] == 16


def test_read_scnm_extracts_only_its_two_files(tmp_path):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for name, data in [("m_weights.h5", b"h5data"), ("m_metadata.json", b'{"apix": 50.0}'),
                           ("../evil.txt", b"x")]:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    path = tmp_path / "m.scnm"
    path.write_bytes(buf.getvalue())
    out = tmp_path / "out"
    out.mkdir()
    h5, meta = easymode_hub.read_scnm(str(path), str(out))
    assert meta == {"apix": 50.0} and open(h5, "rb").read() == b"h5data"
    assert sorted(p.name for p in out.iterdir()) == ["weights.h5"]
    assert not (tmp_path / "evil.txt").exists()


# --- native 3D (.h5) networks -------------------------------------------------------------------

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


# --- tiled inference ----------------------------------------------------------------------------

class _Identity(torch.nn.Module):
    """foreground_logit = input, so the tiled output must reproduce sigmoid(input) exactly."""

    def foreground_logit(self, x):
        return x.clone()


@pytest.mark.parametrize("family,ntta,window", [
    ("ais", 8, {"roi": [16, 32, 32], "margin_lo": [4, 6, 6], "margin_hi": [4, 6, 6],
                "multiple": [1, 16, 16], "fixed": [True, False, False]}),
    ("ais", 2, {"roi": [24, 48, 48], "margin_lo": [8, 6, 6], "margin_hi": [7, 6, 6],
                "multiple": [1, 16, 16], "fixed": [False, False, False], "pad": ["edge", "reflect", "reflect"]}),
    ("easymode-3d", 16, {"roi": [32, 32, 32], "margin_lo": [8, 8, 8], "margin_hi": [8, 8, 8],
                         "multiple": [16, 16, 16], "fixed": [False, False, False]}),
])
def test_tiled_runner_covers_every_voxel_once(family, ntta, window):
    torch.manual_seed(0)
    vol = torch.randn(37, 45, 29)  # odd sizes, smaller and larger than the windows
    out = torch.full(vol.shape, -1.0)
    hits = torch.zeros(vol.shape, dtype=torch.int32)

    def sink(z, y, x, p):
        r = (slice(z, z + p.shape[0]), slice(y, y + p.shape[1]), slice(x, x + p.shape[2]))
        out[r] = p
        hits[r] += 1

    runner = tiled.TiledRunner(_Identity(), window, "cpu", batch_size=3, tta=tiled.tta_ops(family, ntta))
    runner.run(vol, tiled.Normalizer("none", vol), sink)
    assert torch.all(hits == 1)
    torch.testing.assert_close(out, torch.sigmoid(vol), atol=1e-6, rtol=0)


class _FakeOOM(RuntimeError):
    pass


class _OOMOnce(_Identity):
    """Identity network that raises a (fake) CUDA out-of-memory error on its ``fail_at``-th call."""

    def __init__(self, fail_at):
        super().__init__()
        self.calls, self.fail_at = 0, fail_at

    def foreground_logit(self, x):
        self.calls += 1
        if self.calls == self.fail_at:
            raise _FakeOOM("CUDA out of memory (fake)")
        return x.clone()


_FLEXIBLE_WINDOW = {"roi": [32, 32, 32], "margin_lo": [4, 4, 4], "margin_hi": [4, 4, 4],
                    "multiple": [1, 1, 1], "fixed": [False, False, False]}


@pytest.mark.parametrize("batch_size", [3, 1])  # 3: the batch shrinks (same windows); 1: the window shrinks
def test_tiled_runner_oom_retry_sends_each_core_once(monkeypatch, batch_size):
    monkeypatch.setattr(tiled.TiledRunner, "_is_oom", lambda self, e: isinstance(e, _FakeOOM))
    torch.manual_seed(0)
    vol = torch.randn(37, 45, 29)
    out = torch.full(vol.shape, -1.0)
    hits = torch.zeros(vol.shape, dtype=torch.int32)
    resets = []

    def sink(z, y, x, p):
        r = (slice(z, z + p.shape[0]), slice(y, y + p.shape[1]), slice(x, x + p.shape[2]))
        out[r] = p
        hits[r] += 1

    def reset():
        resets.append(1)
        hits.zero_()

    runner = tiled.TiledRunner(_OOMOnce(fail_at=3), _FLEXIBLE_WINDOW, "cpu", batch_size, tiled.tta_ops("ais", 1))
    runner.run(vol, tiled.Normalizer("none", vol), sink, reset)
    if batch_size > 1:
        assert runner.batch_size == 1 and runner.roi_scale == [1.0] * 3 and not resets
    else:
        assert runner.roi_scale != [1.0] * 3 and resets == [1]
    assert torch.all(hits == 1)
    torch.testing.assert_close(out, torch.sigmoid(vol), atol=1e-6, rtol=0)


def test_label_merger_revert_restores_earlier_claims():
    m = tiled.LabelMerger((1, 1, 4), "cpu")
    r = (slice(None),) * 3
    m.update_binary(r, torch.tensor([[[0.9, 0.1, 0.1, 0.1]]]), 1)
    before = m.labels.clone()
    m.update_binary(r, torch.tensor([[[0.9, 0.9, 0.1, 0.9]]]), 2)
    m.revert(2)
    assert torch.equal(m.labels, before)


def _tiled_soup_predictor(models, window):
    cfg = {"model": {"window": window, "tta": "ais", "ntta": 1, "normalization": None}, "labels": {"x": 1}}
    p = _predictor_with([cfg] * len(models))
    p.models, p._tiled = models, [True] * len(models)
    p.device = torch.device("cpu")
    p._resident, p._force_cpu_assembly = True, False
    p.ntta_requested, p.sw_bs, p.rank = None, 2, 0
    return p


def test_tiled_soup_oom_window_shrink_does_not_double_count(monkeypatch):
    """A soup member whose run restarts with a smaller window must not add its early cores twice."""
    monkeypatch.setattr(tiled.TiledRunner, "_is_oom", lambda self, e: isinstance(e, _FakeOOM))
    torch.manual_seed(0)
    vol = torch.randn(37, 45, 29)
    p = _tiled_soup_predictor([_Identity(), _OOMOnce(fail_at=3)], _FLEXIBLE_WINDOW)
    p.sw_bs = 1  # so the out-of-memory fallback has to shrink the window
    labels = p._segment_volume(vol)
    # mean of two sigmoid(vol) > 0.5  <=>  vol > 0 (double-counted cores would claim vol > -0.69);
    # the per-model float16 buffer rounds sigmoid(vol) to 0.5 for |vol| < ~0.002, so skip those
    clear = vol.abs() > 0.01
    assert torch.equal(labels[clear], (vol[clear] > 0).to(torch.uint8))


def test_octopi_soup_accumulates_inference_tensors():
    """Averaging octopi models' logits (TTA on and off) must not update inference tensors in place."""
    from octopi.pytorch.inference import Predictor
    torch.manual_seed(0)
    cfg = {"model": {"num_classes": 2, "dim_in": 8}, "labels": {"background": 0, "x": 1}}
    p = _predictor_with([cfg, cfg])
    p.models = [torch.nn.Conv3d(1, 2, 1).eval(), torch.nn.Conv3d(1, 2, 1).eval()]
    p.device = p.acc_device = torch.device("cpu")
    p._resident, p._force_cpu_assembly = True, False
    p.sw_bs, p.overlap, p.rank = 1, 0.25, 0
    vol = torch.randn(8, 8, 8)
    for ntta in (1, 2):
        p.ntta_requested = ntta
        probs = Predictor._monai_probabilities(p, [0, 1], vol)
        assert probs.shape == (2, 8, 8, 8)
        torch.testing.assert_close(probs.sum(0), torch.ones(8, 8, 8))


def test_publish_is_atomic_and_leaves_no_temp_files(tmp_path):
    target = tmp_path / "config.yaml"
    easymode_hub._publish(str(target), lambda tmp: open(tmp, "w").write("a: 1\n"))
    with pytest.raises(OSError):
        easymode_hub._publish(str(target), lambda tmp: (open(tmp, "w").write("partial"), _raise(OSError())))
    assert target.read_text() == "a: 1\n"  # the failed write never replaced the published file
    assert [f.name for f in tmp_path.iterdir()] == ["config.yaml"]


def _raise(e):
    raise e


@pytest.mark.parametrize("roi_scale", [(1.0, 1.0, 1.0), (0.75, 0.75, 0.75), (0.5625, 0.5625, 0.5625)])
def test_window_plan_after_oom_shrink_stays_inside_volume(roi_scale):
    # the easymode .h5 window, shrunk the way the out-of-memory fallback does it: rounding the
    # shrunken window up to the multiple of 32 must not leave windows that start past the volume
    window = {"roi": [160, 256, 256], "margin_lo": [32] * 3, "margin_hi": [32] * 3,
              "multiple": [32] * 3, "fixed": [False] * 3}
    shape = (512, 1024, 1024)
    plan = tiled.WindowPlan(shape, window, roi_scale)
    for a, n in zip(plan.axes, shape):
        assert a.roi % 32 == 0
        assert all(s < n for s in a.starts)
        assert a.starts[-1] + a.core >= n  # still covers the axis


def test_tta_inverses():
    x = torch.randn(1, 1, 4, 6, 6)
    for family, n in tiled.TTA_MAX.items():
        ops = tiled.tta_ops(family, n)
        assert len(ops) == n
        assert len({tuple(fwd(x).flatten()[:20].tolist()) for fwd, _ in ops}) == n  # all distinct
        for fwd, inv in ops:
            torch.testing.assert_close(inv(fwd(x)), x)


def test_global_mad_normalization():
    torch.manual_seed(0)
    vol = torch.randn(40, 200, 200) * 3 + 7
    c, s = tiled.global_stats(vol, "global_mad")
    assert abs(c - 7) < 0.05 and abs(s - 3) < 0.1
    # affine invariance: octopi's z-scored input gives the same normalized values
    zs = (vol - vol.mean()) / vol.std()
    n1, n2 = tiled.Normalizer("global_mad", vol), tiled.Normalizer("global_mad", zs)
    idx = torch.arange(40)
    torch.testing.assert_close(n1(vol, idx), n2(zs, idx), atol=1e-4, rtol=1e-4)


def test_downsample_xy_matches_skimage():
    skimage = pytest.importorskip("skimage.transform")
    rng = np.random.default_rng(1)
    vol = rng.standard_normal((3, 100, 120)).astype(np.float32)
    ref = skimage.resize(vol, (3, 20, 24), anti_aliasing=True)
    out = tiled.downsample_xy(torch.from_numpy(vol), (20, 24), "cpu").numpy()
    # identical up to how the two treat the outermost pixels
    np.testing.assert_allclose(out[:, 2:-2, 2:-2], ref[:, 2:-2, 2:-2], atol=2e-3)


# --- voxel-size rule ----------------------------------------------------------------------------

@pytest.mark.parametrize("tomo,ok", [(7.0, True), (7.84, True), (10.0, True), (13.0, True),
                                     (6.99, False), (13.01, False), (5.0, False), (20.0, False)])
def test_voxel_size_tolerance_10A(tomo, ok):
    assert tiled.voxel_size_ok(tomo, 10.0) == ok
    if ok:
        tiled.check_voxel_size(tomo, 10.0, "m")
    else:
        with pytest.raises(ValueError):
            tiled.check_voxel_size(tomo, 10.0, "m")


def test_voxel_size_tolerance_scales_with_model():
    assert tiled.voxel_size_tolerance(10.0) == pytest.approx(3.0)
    assert tiled.voxel_size_ok(35.0, 50.0) and tiled.voxel_size_ok(65.0, 50.0)
    assert not tiled.voxel_size_ok(34.9, 50.0)
    tiled.check_voxel_size(3.0, None, "octopi model without a voxel size")  # no check


# --- multi-label merge --------------------------------------------------------------------------

def test_label_merger_first_listed_claim_wins():
    m = tiled.LabelMerger((1, 1, 5), "cpu")
    r = (slice(None),) * 3
    a = torch.tensor([[[0.9, 0.6, 0.4, 0.2, 0.55]]])  # e.g. membrane, listed first
    b = torch.tensor([[[0.8, 0.99, 0.45, 0.7, 0.2]]])  # e.g. mitochondrion
    m.update_binary(r, a, 1)
    m.update_binary(r, b, 2)
    # both claim -> first listed even when the second is more confident; neither >0.5 -> 0;
    # only the second claims -> 2; only the first claims -> 1
    assert m.labels.flatten().tolist() == [1, 1, 0, 2, 1]
    assert m.labels.dtype == torch.uint8


def test_label_merger_multiclass_claims():
    m = tiled.LabelMerger((1, 1, 3), "cpu")
    r = (slice(None),) * 3
    probs = torch.tensor([[0.3, 0.6, 0.2], [0.4, 0.3, 0.3], [0.3, 0.1, 0.5]])[:, None, None, :]  # (C, 1, 1, 3)
    fg, idx = probs[1:].max(0)
    m.update(r, fg > probs[0], (idx + 1).to(torch.uint8) + 4)
    # voxel 0: class 1 (0.4) beats background (0.3) although < 0.5; voxel 1: background wins
    assert m.labels.flatten().tolist() == [5, 0, 6]
    m.update_binary(r, torch.ones(1, 1, 3), 9)  # a later model only fills what is still background
    assert m.labels.flatten().tolist() == [5, 9, 6]


def _predictor_with(configs):
    from octopi.pytorch.inference import Predictor
    p = Predictor.__new__(Predictor)
    p._configs = configs
    p.model_weights = [f"m{i}.pth" for i in range(len(configs))]
    p._plan_label_groups()
    return p


def test_label_groups_soup_vs_multiclass():
    rib = {"model": {}, "labels": {"ribosome": 1}}
    atp = {"model": {}, "labels": {"atp-synthase": 1}}
    soup = _predictor_with([rib, rib])
    assert not soup.multiclass and soup._groups == [[0, 1]] and soup.labels == {"ribosome": 1}

    multi = _predictor_with([rib, atp, rib])
    assert multi.multiclass and multi._groups == [[0, 2], [1]]
    assert multi.labels == {"ribosome": 1, "atp-synthase": 2}
    assert multi._label_maps == [{1: 1}, {1: 2}]

    octo = {"model": {}, "labels": {"background": 0, "apo": 1, "ribosome": 2}}
    with pytest.raises(ValueError):  # 'ribosome' from two different label sets
        _predictor_with([octo, rib])
    mixed = _predictor_with([octo, atp])
    assert mixed.labels == {"apo": 1, "ribosome": 2, "atp-synthase": 3}
