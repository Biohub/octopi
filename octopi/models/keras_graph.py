"""Build a PyTorch network from a Keras Functional model saved as a full-model .h5 (no TensorFlow).

Used for easymode's Ais ``.scnm`` networks (``ezm-3d`` slab models and ``ezm-2d`` 2.5D models),
whose architecture ships as JSON inside every file. Rather than hand-porting each architecture,
the graph is reduced to a compact, YAML-friendly *layer spec* (``spec_from_keras_config``) and
executed by ``KerasGraphNet``.

Only what those networks use is supported. Anything else raises, so an unfamiliar architecture
fails loudly instead of silently running wrong:

    InputLayer, Conv{2,3}D, Conv{2,3}DTranspose (kernel == stride), BatchNormalization,
    MaxPooling{2,3}D, Concatenate, Dropout (identity at inference); relu / sigmoid / linear

Conventions:
  * Tensors are channels-first ``(B, C, *spatial)`` with the spatial axes in **Keras order**
    (for Ais slab models that is ``(Y, X, Z)``). Callers transpose from octopi's ``(Z, Y, X)``.
  * Keras 'same' padding (asymmetric for strides and even kernels) is reproduced explicitly;
    BatchNormalization runs with its moving statistics and Keras epsilon.
"""
import json
import math
import os
import tarfile
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_ACTIVATIONS = {"linear": lambda x: x, "relu": F.relu, "sigmoid": torch.sigmoid}


def _ntuple(v, n):
    return list(v) if isinstance(v, (list, tuple)) else [v] * n


def spec_from_keras_config(model_config) -> Dict:
    """Reduce a Keras Functional ``model_config`` (dict or JSON string) to a minimal layer spec."""
    if isinstance(model_config, (str, bytes)):
        model_config = json.loads(model_config)
    if model_config.get("class_name") not in ("Functional", "Model"):
        raise ValueError(f"Only Keras Functional models are supported, got {model_config.get('class_name')!r}.")
    cfg = model_config["config"]
    if len(cfg["input_layers"]) != 1 or len(cfg["output_layers"]) != 1:
        raise ValueError("Only single-input, single-output models are supported.")

    def unsupported(name, what):
        return ValueError(f"Layer {name!r}: {what} is not supported.")

    layers = []
    for layer in cfg["layers"]:
        cls, c, name = layer["class_name"], layer["config"], layer["name"]
        nodes = layer.get("inbound_nodes") or []
        if len(nodes) > 1:
            raise unsupported(name, "a layer called more than once")
        entry = {"name": name, "inputs": [n[0] for n in nodes[0]] if nodes else []}

        if cls == "InputLayer":
            shape = c.get("batch_input_shape") or c.get("batch_shape")
            entry.update(op="input", ndim=len(shape) - 2, channels=shape[-1])
        elif cls in ("Conv2D", "Conv3D", "Conv2DTranspose", "Conv3DTranspose"):
            nd = int(cls[4])
            entry.update(
                op="conv_transpose" if cls.endswith("Transpose") else "conv",
                ndim=nd,
                filters=c["filters"],
                kernel_size=_ntuple(c["kernel_size"], nd),
                strides=_ntuple(c.get("strides", 1), nd),
                padding=c.get("padding", "valid"),
                use_bias=c.get("use_bias", True),
                activation=c.get("activation", "linear"),
            )
            if c.get("data_format", "channels_last") != "channels_last":
                raise unsupported(name, "channels_first")
            if c.get("groups", 1) != 1 or any(d != 1 for d in _ntuple(c.get("dilation_rate", 1), nd)):
                raise unsupported(name, "a grouped or dilated convolution")
            if entry["activation"] not in _ACTIVATIONS:
                raise unsupported(name, f"activation {entry['activation']!r}")
            if entry["op"] == "conv_transpose" and (
                entry["kernel_size"] != entry["strides"] or c.get("output_padding") is not None
            ):
                raise unsupported(name, "a transposed convolution with kernel != stride")
        elif cls == "BatchNormalization":
            if not (c.get("center", True) and c.get("scale", True)):
                raise unsupported(name, "BatchNormalization without center/scale")
            axis = c.get("axis", -1)
            entry.update(op="batchnorm", axis=axis[0] if isinstance(axis, list) else axis,
                         epsilon=c.get("epsilon", 1e-3))
        elif cls in ("MaxPooling2D", "MaxPooling3D"):
            nd = int(cls[-2])
            pool = _ntuple(c.get("pool_size", 2), nd)
            entry.update(op="maxpool", ndim=nd, pool_size=pool,
                         strides=_ntuple(c["strides"], nd) if c.get("strides") is not None else pool,
                         padding=c.get("padding", "valid"))
        elif cls == "Concatenate":
            entry.update(op="concat", axis=c.get("axis", -1))
        elif cls == "Dropout":
            entry.update(op="identity")
        else:
            raise unsupported(name, f"Keras layer type {cls}")

        if entry.get("padding", "valid") not in ("same", "valid"):
            raise unsupported(name, f"padding {entry['padding']!r}")
        layers.append(entry)

    return {"layers": layers, "output": cfg["output_layers"][0][0]}


def _same_pads(sizes, kernel, strides):
    """F.pad argument (last spatial dim first) reproducing TF 'same' padding."""
    pads = []
    for n, k, s in zip(reversed(sizes), reversed(kernel), reversed(strides)):
        total = max((math.ceil(n / s) - 1) * s + k - n, 0)
        pads += [total // 2, total - total // 2]
    return pads


class _Conv(nn.Module):
    """Conv or transposed conv (kernel == stride) with Keras padding and a fused activation."""

    def __init__(self, spec, in_ch):
        super().__init__()
        self.spec = spec
        self.transpose = spec["op"] == "conv_transpose"
        io = (in_ch, spec["filters"]) if self.transpose else (spec["filters"], in_ch)
        self.weight = nn.Parameter(torch.empty(*io, *spec["kernel_size"]))
        self.bias = nn.Parameter(torch.empty(spec["filters"])) if spec["use_bias"] else None
        self.activation = _ACTIVATIONS[spec["activation"]]

    def forward(self, x):
        s = self.spec
        if self.transpose:   # kernel == stride: output is exactly n * stride for 'same' and 'valid'
            fn = F.conv_transpose2d if s["ndim"] == 2 else F.conv_transpose3d
            return self.activation(fn(x, self.weight, self.bias, s["strides"]))
        if s["padding"] == "same":
            pads = _same_pads(x.shape[2:], s["kernel_size"], s["strides"])
            if any(pads):
                x = F.pad(x, pads)
        fn = F.conv2d if s["ndim"] == 2 else F.conv3d
        return self.activation(fn(x, self.weight, self.bias, s["strides"]))


class _BatchNorm(nn.Module):
    def __init__(self, spec, ch):
        super().__init__()
        self.eps = spec["epsilon"]
        self.weight = nn.Parameter(torch.ones(ch))
        self.bias = nn.Parameter(torch.zeros(ch))
        self.register_buffer("running_mean", torch.zeros(ch))
        self.register_buffer("running_var", torch.ones(ch))

    def forward(self, x):
        return F.batch_norm(x, self.running_mean, self.running_var, self.weight, self.bias, eps=self.eps)


def _max_pool(x, s):
    if s["padding"] == "same":
        pads = _same_pads(x.shape[2:], s["pool_size"], s["strides"])
        if any(pads):
            x = F.pad(x, pads, value=float("-inf"))
    return (F.max_pool2d if s["ndim"] == 2 else F.max_pool3d)(x, s["pool_size"], s["strides"])


class KerasGraphNet(nn.Module):
    """Execute a layer spec from ``spec_from_keras_config``.

    Args:
        spec: The layer spec.
        output_logits: If True and the output layer ends in a sigmoid, return the pre-sigmoid logits.
    """

    def __init__(self, spec: Dict, output_logits: bool = False):
        super().__init__()
        self.layers = [dict(layer) for layer in spec["layers"]]
        self.output_name = spec["output"]
        self.ops = nn.ModuleDict()
        channels, ranks = {}, {}

        for layer in self.layers:
            name, op, ins = layer["name"], layer["op"], layer["inputs"]
            if op == "input":
                self.ndim = layer["ndim"]
                channels[name], ranks[name] = layer["channels"], layer["ndim"] + 2
                continue
            in_ch, rank = channels[ins[0]], ranks[ins[0]]
            if op in ("batchnorm", "concat") and layer["axis"] not in (-1, rank - 1):
                raise ValueError(f"Layer {name!r}: only the channel axis is supported.")
            if op in ("conv", "conv_transpose"):
                if output_logits and name == self.output_name and layer["activation"] == "sigmoid":
                    layer["activation"] = "linear"
                self.ops[name] = _Conv(layer, in_ch)
                in_ch = layer["filters"]
            elif op == "batchnorm":
                self.ops[name] = _BatchNorm(layer, in_ch)
            elif op == "concat":
                in_ch = sum(channels[i] for i in ins)
            channels[name], ranks[name] = in_ch, rank

        # index of the last layer that reads each tensor, so forward() can free it right after
        self._last_use = {i: idx for idx, layer in enumerate(self.layers) for i in layer["inputs"]}

    def forward(self, x):
        values = {}
        for idx, layer in enumerate(self.layers):
            name, op = layer["name"], layer["op"]
            ins = [values[i] for i in layer["inputs"]]
            if op == "input":
                out = x
            elif name in self.ops:
                out = self.ops[name](ins[0])
            elif op == "maxpool":
                out = _max_pool(ins[0], layer)
            elif op == "concat":
                out = torch.cat(ins, dim=1)
            else:   # identity (Dropout)
                out = ins[0]
            values[name] = out
            for i in set(layer["inputs"]):   # 3D activations are large: drop them once unused
                if self._last_use[i] == idx:
                    del values[i]
        return values[self.output_name]


def load_keras_h5_weights(model: KerasGraphNet, h5_path: str) -> Dict[str, torch.Tensor]:
    """Return a state dict for ``model`` from a Keras full-model (or weights-only) .h5 file."""
    import h5py
    import numpy as np

    # Keras weight name -> PyTorch name
    names = {"kernel": "weight", "bias": "bias", "gamma": "weight", "beta": "bias",
             "moving_mean": "running_mean", "moving_variance": "running_var"}
    expected = model.state_dict()
    state = {}
    with h5py.File(h5_path, "r") as f:
        root = f["model_weights"] if "model_weights" in f else f
        for layer in model.ops:
            if layer not in root:
                raise ValueError(f"{h5_path}: no weights for layer {layer!r}.")
            group = root[layer]
            for wname in group.attrs["weight_names"]:
                wname = wname.decode("utf8") if isinstance(wname, bytes) else str(wname)
                kind = wname.split("/")[-1].split(":")[0]
                if kind not in names:
                    raise ValueError(f"Layer {layer!r}: unexpected weight {wname!r}.")
                value = group[wname][()]
                if kind == "kernel":
                    # Conv (k..., in, out) -> (out, in, k...); transposed (k..., out, in) -> (in, out, k...).
                    # Both are the same permutation: the last two axes, swapped, moved to the front.
                    nd = value.ndim - 2
                    value = np.transpose(value, (nd + 1, nd) + tuple(range(nd)))
                key = f"ops.{layer}.{names[kind]}"
                tensor = torch.from_numpy(np.ascontiguousarray(value, dtype=np.float32))
                if key not in expected or tensor.shape != expected[key].shape:
                    raise ValueError(f"{key}: Keras weight {wname!r} {tuple(tensor.shape)} does not fit the model.")
                state[key] = tensor

    missing = set(expected) - set(state)
    if missing:
        raise ValueError(f"Conversion left parameters unset: {sorted(missing)}")
    return state


def convert_keras_h5(h5_path: str, output_logits: bool = False) -> Tuple[Dict, Dict[str, torch.Tensor]]:
    """Return ``(spec, state_dict)`` for a Keras full-model .h5."""
    import h5py

    with h5py.File(h5_path, "r") as f:
        if "model_config" not in f.attrs:
            raise ValueError(f"{h5_path} has no model_config (it is a weights-only file).")
        spec = spec_from_keras_config(f.attrs["model_config"])
    return spec, load_keras_h5_weights(KerasGraphNet(spec, output_logits=output_logits), h5_path)


def read_scnm(scnm_path: str, out_dir: str) -> Tuple[str, Dict]:
    """Extract an Ais ``.scnm`` (tar of ``<title>_weights.h5`` + ``<title>_metadata.json``) safely.

    Only those two regular-file members are read, and the weights are written to a fixed name in
    ``out_dir``, so a crafted archive cannot write anywhere else. Returns ``(h5_path, metadata)``.
    """
    with tarfile.open(scnm_path, "r") as tar:
        members = {}
        for m in tar.getmembers():
            for suffix in ("_weights.h5", "_metadata.json"):
                if m.isfile() and os.path.basename(m.name).endswith(suffix):
                    members[suffix] = m
        if len(members) != 2:
            raise ValueError(f"{scnm_path} is not an Ais model (expected *_weights.h5 and *_metadata.json).")

        metadata = json.loads(tar.extractfile(members["_metadata.json"]).read().decode("utf8"))
        h5_path = os.path.join(out_dir, "weights.h5")
        with tar.extractfile(members["_weights.h5"]) as src, open(h5_path, "wb") as dst:
            while chunk := src.read(1 << 22):
                dst.write(chunk)
    return h5_path, metadata


class myKerasGraphNet:
    """octopi model builder for a KerasGraphNet whose layer spec is stored in the model config
    under ``graph``. Inference only: used to run pretrained easymode (Ais) networks."""

    def __init__(self):
        self.model = None
        self.config = None

    def build_model(self, config: dict):
        if "graph" not in config:
            raise ValueError("A KerasGraphNet model config needs the network's layer spec under 'graph'.")
        self.config = config
        self.model = KerasGraphNet(config["graph"])
        return self.model

    def bayesian_search(self, trial, num_classes: int):
        raise NotImplementedError(
            "KerasGraphNet is only used to run pretrained easymode networks; it is not part of model-explore."
        )

    def get_model_parameters(self):
        if self.model is None:
            raise ValueError("Model has not been initialized. Call build_model() first.")
        return self.config
