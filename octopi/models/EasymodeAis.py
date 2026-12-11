"""PyTorch runner for easymode networks published in the Ais ``.scnm`` format.

easymode (https://github.com/mgflast/easymode, Mart G. F. Last) publishes most of its pretrained
networks as Ais ``.scnm`` files. A ``.scnm`` is a tar archive holding a Keras 2 full-model HDF5 file
(``<title>_weights.h5``: the layer graph as JSON in the ``model_config`` attribute, plus the weights)
and a ``<title>_metadata.json`` (pixel size, input depth, normalization, ...).

Two families are published, both plain U-Nets (ReLU convs, BatchNorm, max pooling, transposed-conv
upsampling, skip concatenation, sigmoid output):

* ``ezm-2d`` ("2.5D"): a 2D U-Net whose input channels are ``depth`` consecutive Z slices; it
  predicts the centre slice. Run once per slice.
* ``ezm-3d`` ("slab"): a 3D U-Net on a ``depth``-slice slab, emitting a full slab; only the central
  slices of each slab are reliable (the model was trained with Z jitter of +-z_jitter/2).

Both process XY at the pixel size in the metadata (``apix``, 10-50 A) and Z at the tomogram's own
spacing.

Instead of hard-coding those layouts, ``KerasGraphNet`` rebuilds the network from the layer graph
stored in the file (a small, closed set of Keras layer types), so every published variant loads
the same way and parity with the Keras original follows from the graph itself. The graph is kept
in octopi's model config (``model.graph``), so the PyTorch module can be rebuilt without the
original file. ``EasymodeAisNet`` wraps that network so it takes and returns 3D volumes like every
other octopi model.

Only this code ships with octopi. The weights are GPL-3.0 licensed by their author and are
downloaded and converted on the user's machine (see ``octopi.utils.easymode_hub``).
"""
import json
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Keras layer classes the graph runner understands; anything else is rejected at conversion time.
_CONV = {"Conv2D": 2, "Conv3D": 3}
_DECONV = {"Conv2DTranspose": 2, "Conv3DTranspose": 3}
_POOL = {"MaxPooling2D": 2, "MaxPooling3D": 3}
_SUPPORTED = set(_CONV) | set(_DECONV) | set(_POOL) | {"InputLayer", "BatchNormalization", "Dropout", "Concatenate"}
_ACTIVATIONS = {"linear", "relu", "sigmoid"}


def _tuple(v, n):
    return tuple(int(i) for i in v) if isinstance(v, (list, tuple)) else (int(v),) * n


def parse_keras_graph(model_config) -> Dict:
    """Reduce a Keras functional ``model_config`` (dict or JSON string) to octopi's graph spec.

    Returns ``{"input_shape": [...], "output": name, "layers": [...]}`` where each layer is a small
    dict with its type, inbound layer names and the few settings needed to run it.
    """
    if isinstance(model_config, (str, bytes)):
        model_config = json.loads(model_config)
    cfg = model_config["config"]
    layers, input_shape = [], None
    for layer in cfg["layers"]:
        cls, c, name = layer["class_name"], layer["config"], layer["name"]
        if cls not in _SUPPORTED:
            raise ValueError(f"Keras layer type {cls!r} ({name}) is not supported by octopi's easymode runner.")
        inbound = [n[0] for node in layer.get("inbound_nodes", []) for n in node]
        spec = {"name": name, "type": cls, "inputs": inbound}
        if cls == "InputLayer":
            input_shape = list(c.get("batch_input_shape") or c.get("batch_shape"))[1:]
        elif cls in _CONV or cls in _DECONV:
            n = _CONV.get(cls) or _DECONV.get(cls)
            act = c.get("activation", "linear")
            if act not in _ACTIVATIONS:
                raise ValueError(f"Activation {act!r} in {name} is not supported.")
            if c.get("data_format", "channels_last") != "channels_last" or _tuple(c.get("dilation_rate", 1), n) != (1,) * n:
                raise ValueError(f"{name}: only channels_last, undilated convolutions are supported.")
            spec.update(filters=int(c["filters"]), kernel=list(_tuple(c["kernel_size"], n)),
                        strides=list(_tuple(c.get("strides", 1), n)), padding=c.get("padding", "valid"),
                        activation=act, bias=bool(c.get("use_bias", True)))
            if cls in _CONV and spec["padding"] == "same" and (any(s != 1 for s in spec["strides"]) or any(k % 2 == 0 for k in spec["kernel"])):
                raise ValueError(f"{name}: 'same' padding is only supported for stride-1, odd-sized kernels.")
            if cls in _DECONV and spec["kernel"] != spec["strides"]:
                raise ValueError(f"{name}: transposed convolutions must have kernel size == stride.")
        elif cls in _POOL:
            n = _POOL[cls]
            pool = list(_tuple(c.get("pool_size", 2), n))
            strides = list(_tuple(c.get("strides") or pool, n))
            if pool != strides:
                raise ValueError(f"{name}: pooling with pool_size != strides is not supported.")
            spec.update(pool=pool, padding=c.get("padding", "valid"))
        elif cls == "BatchNormalization":
            spec.update(epsilon=float(c.get("epsilon", 1e-3)), center=bool(c.get("center", True)),
                        scale=bool(c.get("scale", True)))
        elif cls == "Concatenate":
            spec.update(axis=int(c.get("axis", -1)))
        layers.append(spec)
    if input_shape is None:
        raise ValueError("The Keras model has no InputLayer.")
    outputs = cfg["output_layers"]
    if len(outputs) != 1:
        raise ValueError("Only single-output models are supported.")
    return {"input_shape": input_shape, "output": outputs[0][0], "layers": layers}


class KerasGraphNet(nn.Module):
    """Runs a graph produced by ``parse_keras_graph`` in PyTorch.

    Tensors keep Keras' spatial axis order in PyTorch's channels-first layout: a Keras input of
    shape (Y, X, Z, C) is a PyTorch tensor (B, C, Y, X, Z). ``forward`` returns the output layer's
    pre-activation (the foreground logit); the final sigmoid is left to the caller.
    """

    def __init__(self, graph: Dict):
        super().__init__()
        self.graph = graph
        self.output_name = graph["output"]
        self.layers = nn.ModuleDict()
        self.ndim = len(graph["input_shape"]) - 1
        channels = {}
        rank = self.ndim
        for spec in graph["layers"]:
            name, t = spec["name"], spec["type"]
            if t == "InputLayer":
                channels[name] = int(graph["input_shape"][-1])
                continue
            cin = [channels[i] for i in spec["inputs"]]
            if t in _CONV or t in _DECONV:
                n = _CONV.get(t) or _DECONV.get(t)
                if n != rank:
                    raise ValueError(f"{name}: {n}D layer in a {rank}D network.")
                if t in _CONV:
                    Conv = nn.Conv2d if n == 2 else nn.Conv3d
                    pad = [k // 2 for k in spec["kernel"]] if spec["padding"] == "same" else 0
                    self.layers[name] = Conv(cin[0], spec["filters"], spec["kernel"], stride=spec["strides"],
                                             padding=pad, bias=spec["bias"])
                else:
                    Deconv = nn.ConvTranspose2d if n == 2 else nn.ConvTranspose3d
                    self.layers[name] = Deconv(cin[0], spec["filters"], spec["kernel"], stride=spec["strides"], bias=spec["bias"])
                channels[name] = spec["filters"]
            elif t == "BatchNormalization":
                BN = nn.BatchNorm2d if rank == 2 else nn.BatchNorm3d
                self.layers[name] = BN(cin[0], eps=spec["epsilon"], affine=True)
                channels[name] = cin[0]
            elif t == "Concatenate":
                if spec["axis"] not in (-1, rank + 1):
                    raise ValueError(f"{name}: only channel-axis concatenation is supported.")
                channels[name] = sum(cin)
            else:  # pooling, dropout: channel count unchanged
                channels[name] = cin[0]
        if self.output_name not in channels:
            raise ValueError(f"Output layer {self.output_name!r} is not in the graph.")
        out_spec = next(s for s in graph["layers"] if s["name"] == self.output_name)
        if out_spec.get("activation") != "sigmoid" or channels[self.output_name] != 1:
            raise ValueError("Expected a single-channel sigmoid output layer.")
        self._specs = {s["name"]: s for s in graph["layers"]}
        # index of the last layer that reads each value, so activations are freed as soon as
        # possible (keeps peak memory near that of a hand-written U-Net)
        self._last_use = {}
        for i, s in enumerate(graph["layers"]):
            for inp in s["inputs"]:
                self._last_use[inp] = i

    def forward(self, x):
        values = {}
        for i, spec in enumerate(self.graph["layers"]):
            name, t = spec["name"], spec["type"]
            if t == "InputLayer":
                values[name] = x
                continue
            ins = [values[i] for i in spec["inputs"]]
            if t in _CONV or t in _DECONV:
                y = self.layers[name](ins[0])
                if spec["activation"] == "relu":
                    y = F.relu(y, inplace=True)
                elif spec["activation"] == "sigmoid" and name != self.output_name:
                    y = torch.sigmoid(y)
            elif t == "BatchNormalization":
                y = self.layers[name](ins[0])
            elif t in _POOL:
                pool = F.max_pool2d if self.ndim == 2 else F.max_pool3d
                y = pool(ins[0], spec["pool"], spec["pool"], ceil_mode=spec["padding"] == "same")
            elif t == "Concatenate":
                y = torch.cat(ins, dim=1)
            else:  # Dropout: identity at inference
                y = ins[0]
            values[name] = y
            for inp in spec["inputs"]:
                if self._last_use.get(inp) == i:
                    del values[inp]
        return values[self.output_name]


def convert_scnm_h5(h5_path: str, net: KerasGraphNet) -> Dict[str, torch.Tensor]:
    """State dict for ``net`` from the weights in an Ais full-model .h5 (read with h5py only)."""
    import h5py

    state = {}
    with h5py.File(h5_path, "r") as f:
        root = f["model_weights"] if "model_weights" in f else f
        for name, module in net.layers.items():
            if name not in root:
                raise ValueError(f"{h5_path}: no weights for layer {name!r}.")
            group = root[name]
            names = [n.decode() if isinstance(n, bytes) else str(n) for n in group.attrs["weight_names"]]
            tensors = {n.split("/")[-1].split(":")[0]: group[n][()] for n in names}
            spec = net._specs[name]
            if spec["type"] in _CONV or spec["type"] in _DECONV:
                k = tensors["kernel"]
                n = k.ndim - 2
                # Keras conv kernel (k..., in, out) -> torch (out, in, k...); a Keras transposed
                # kernel (k..., out, in) -> torch (in, out, k...): the same axis permutation.
                k = np.transpose(k, (n + 1, n) + tuple(range(n)))
                params = {"weight": k}
                if spec["bias"]:
                    params["bias"] = tensors["bias"]
            elif spec["type"] == "BatchNormalization":
                c = module.num_features
                params = {
                    "weight": tensors.get("gamma", np.ones(c, np.float32)),
                    "bias": tensors.get("beta", np.zeros(c, np.float32)),
                    "running_mean": tensors["moving_mean"],
                    "running_var": tensors["moving_variance"],
                }
            else:
                continue
            own = module.state_dict()
            for pname, value in params.items():
                t = torch.from_numpy(np.ascontiguousarray(value, dtype=np.float32))
                if t.shape != own[pname].shape:
                    raise ValueError(f"{name}.{pname}: file has {tuple(t.shape)}, network expects {tuple(own[pname].shape)}.")
                state[f"layers.{name}.{pname}"] = t
    for key, value in net.state_dict().items():
        if key not in state:
            if key.endswith("num_batches_tracked"):
                state[key] = value
            else:
                raise ValueError(f"Conversion left {key} unset.")
    return state


def convert_scnm(h5_path: str, model: "EasymodeAisNet") -> Dict[str, torch.Tensor]:
    """State dict for an ``EasymodeAisNet`` (as built from an octopi model config)."""
    return {f"net.{k}": v for k, v in convert_scnm_h5(h5_path, model.net).items()}


class EasymodeAisNet(nn.Module):
    """3D-in, 3D-out wrapper around an easymode Ais network.

    Input ``(B, 1, Z, Y, X)``, output two-channel logits ``(B, 2, Z, Y, X)`` = ``[0, z]`` (so
    softmax/argmax over classes equals ``sigmoid(z) > 0.5``, like ``EasymodeUNet``). Only the Z
    range in ``z_margins`` from each end is left out: those slices lack the network's Z context
    and are returned as 0. octopi's tiled inference uses only the central part of every window.

    layouts:
      * ``2.5d`` — the 2D network sees ``depth`` slices as channels and predicts slice
        ``depth // 2`` of them; it is run for every Z position of the window.
      * ``slab`` — the 3D network takes exactly ``depth`` slices; the window's Z size must be
        ``depth``.
    """

    def __init__(self, graph: Dict, layout: str, depth: int, z_margins: List[int]):
        super().__init__()
        if layout not in ("2.5d", "slab"):
            raise ValueError(f"Unknown easymode Ais layout {layout!r}.")
        self.net = KerasGraphNet(graph)
        self.layout = layout
        self.depth = int(depth)
        self.z_margins = [int(m) for m in z_margins]
        self.slices_per_call = 16  # 2.5d: slices per network call; lowered on CUDA OOM

    def foreground_logit(self, x):
        b, _, nz, ny, nx = x.shape
        if self.layout == "slab":
            if nz != self.depth:
                raise ValueError(f"slab model expects {self.depth} slices per window, got {nz}.")
            y = self.net(x.permute(0, 1, 3, 4, 2))  # (B, 1, Y, X, Z)
            return y.permute(0, 1, 4, 2, 3)
        lo, hi = self.z_margins
        if nz < self.depth:
            raise ValueError(f"2.5d model needs at least {self.depth} slices per window, got {nz}.")
        # windows[i, j] = slices j .. j+depth-1 of batch entry i, predicting slice j + lo. A view:
        # only one network call's worth of slices is ever copied (merging the batch and slice axes
        # with a reshape would copy all of them, depth times the window).
        windows = x[:, 0].unfold(1, self.depth, 1)  # (B, Z-depth+1, Y, X, depth)
        n = windows.shape[1]
        z = x.new_zeros((b, 1, nz, ny, nx))
        step = max(1, int(self.slices_per_call))
        for s in range(0, b * n, step):
            e = min(s + step, b * n)
            # the call's slices, in (entry, slice) order, may span consecutive batch entries
            parts = [(i, max(s - i * n, 0), min(e - i * n, n)) for i in range(s // n, (e - 1) // n + 1)]
            chunk = torch.cat([windows[i, j0:j1].permute(0, 3, 1, 2) for i, j0, j1 in parts])  # slices as channels
            y = self.net(chunk)[:, 0].to(z.dtype)  # (N, Y, X)
            k = 0
            for i, j0, j1 in parts:
                z[i, 0, lo + j0:lo + j1] = y[k:k + j1 - j0]
                k += j1 - j0
        return z

    def forward(self, x):
        z = self.foreground_logit(x)
        return torch.cat([torch.zeros_like(z), z], dim=1)


class myEasymodeAis:
    """octopi model builder for easymode Ais networks. Inference only."""

    def __init__(self):
        self.model = None
        self.config = None

    def build_model(self, config: dict):
        """
        Args:
            config (dict): needs ``graph`` (from ``parse_keras_graph``), ``layout`` ('2.5d' or
                'slab'), ``depth`` and ``window`` (whose ``margin_lo``/``margin_hi`` give the Z
                margins). ``num_classes`` must be 2.
        """
        if config.get("num_classes", 2) != 2:
            raise ValueError("easymode networks predict a single foreground class (num_classes must be 2).")
        window = config["window"]
        self.config = config
        self.model = EasymodeAisNet(
            config["graph"], config["layout"], config["depth"],
            [window["margin_lo"][0], window["margin_hi"][0]],
        )
        return self.model

    def bayesian_search(self, trial, num_classes: int):
        raise NotImplementedError("easymode networks are pretrained only; they are not part of model-explore.")

    def get_model_parameters(self):
        if self.model is None:
            raise ValueError("Model has not been initialized. Call build_model() first.")
        return self.config
