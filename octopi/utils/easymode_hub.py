"""Run pretrained easymode networks in octopi: '--model-weights easymode:<feature>[/<version>]'.

easymode (https://github.com/mgflast/easymode, Mart G. F. Last) publishes pretrained cryo-ET
segmentation networks on the Hugging Face Hub. Those weights are licensed GPL-3.0 by their
author, so octopi (MIT) never bundles or re-hosts them. Instead this module:

  1. reads easymode's model registry and downloads the requested network from the author's repo,
  2. converts it to a PyTorch state dict on the user's machine (no TensorFlow),
  3. writes a matching octopi model config next to it in the local cache.

Two kinds of network are supported:
  * native 3D networks (.h5), run as an EasymodeUNet through octopi's sliding-window inference;
  * Ais 3D slab networks (.scnm, versions ending in '-3d'), run as a KerasGraphNet through
    octopi.pytorch.slab_inference.
easymode's 2.5D networks (.scnm, versions ending in '-2.5d') are not supported yet.
"""
import json
import os
import tempfile
from typing import Optional, Tuple

import torch
from huggingface_hub import hf_hub_download

from octopi.models.EasymodeUNet import myEasymodeUNet
from octopi.models.easymode_convert import convert_h5
from octopi.models.keras_graph import convert_keras_h5, read_scnm
from octopi.utils import io

EASYMODE_REPO_ID = "mgflast/easymode-v2"
REGISTRY_FILENAME = "registry.json"
DIM_IN = 160  # easymode's training box size; a multiple of the network's total stride (32)
# Ais slab networks see Z at the tomogram's native sampling (only XY is rescaled to the model's
# apix), so they expect easymode's 10 Å tomograms whatever their XY pixel size.
SLAB_INPUT_VOXEL_SIZE = 10.0

LICENSE_NOTICE = (
    "Note: easymode networks are by Mart G. F. Last (https://github.com/mgflast/easymode) and are "
    "licensed GPL-3.0. They are downloaded from the author's Hugging Face repo "
    f"({EASYMODE_REPO_ID}) and converted locally; octopi does not redistribute them. If you use "
    "them, please cite easymode: https://www.biorxiv.org/content/10.64898/2026.05.19.726344v1"
)


def _download(filename: str, cache_dir: str) -> str:
    try:
        return hf_hub_download(repo_id=EASYMODE_REPO_ID, filename=filename, cache_dir=cache_dir)
    except Exception as online_error:
        # Offline (e.g. a GPU node without internet): fall back to a previously cached copy.
        try:
            return hf_hub_download(
                repo_id=EASYMODE_REPO_ID, filename=filename, cache_dir=cache_dir, local_files_only=True
            )
        except Exception:
            raise ValueError(
                f"Could not download '{filename}' from the Hugging Face Hub repo "
                f"'{EASYMODE_REPO_ID}', and no cached copy exists. Original error: {online_error}"
            ) from online_error


def load_registry(cache_dir: str) -> dict:
    with open(_download(REGISTRY_FILENAME, cache_dir)) as f:
        return json.load(f)


def _family(tag: str, entry: dict) -> Optional[str]:
    """'h5' (native 3D), 'slab' (Ais 3D slab), '2.5d' (Ais 2.5D), or None if unknown.

    The registry has no arch field for .scnm entries; easymode's version tags name the family.
    """
    weights = entry.get("weights", "")
    if weights.endswith(".h5"):
        return "h5"
    if weights.endswith(".scnm"):
        if tag.endswith("-3d"):
            return "slab"
        if tag.endswith("-2.5d"):
            return "2.5d"
    return None


def supported_features(registry: dict) -> list:
    """Features with at least one version octopi can run."""
    return sorted(
        feat for feat, info in registry.items()
        if any(_family(t, m) in ("h5", "slab") for t, m in (info.get("models") or {}).items())
    )


def select_entry(registry: dict, spec: str) -> Tuple[str, str, dict]:
    """Pick (feature, version, registry entry) for a 'feature' or 'feature/version' spec.

    Without an explicit version a native 3D .h5 is preferred (easymode's default if it is one,
    otherwise the newest), then easymode's default Ais 3D slab network.
    """
    feature, _, version = spec.strip().partition("/")
    # Accept copick-style names ('atp-synthase') as well as easymode's ('atp_synthase').
    key = feature if feature in registry else feature.replace("-", "_")
    supported = supported_features(registry)
    if key not in registry:
        raise ValueError(f"easymode has no feature '{feature}'. Supported in octopi: {supported}")

    models = registry[key].get("models") or {}
    if version:
        if version not in models:
            raise ValueError(f"easymode feature '{key}' has no version '{version}'. Available: {sorted(models)}")
        candidates = [version]
    else:
        default = registry[key].get("default")
        newest = sorted((t for t in models if t != default),
                        key=lambda t: str(models[t].get("timestamp", "")), reverse=True)
        candidates = [t for t in [default] + newest if t in models]
        candidates.sort(key=lambda t: _family(t, models[t]) != "h5")   # stable: keeps the order above

    for tag in candidates:
        if _family(tag, models[tag]) in ("h5", "slab"):
            return key, tag, models[tag]

    if any(_family(t, models[t]) == "2.5d" for t in candidates):
        raise ValueError(
            f"easymode '{key}' ({', '.join(candidates)}) is a 2.5D network, which octopi does not "
            f"support yet. Supported features: {supported}"
        )
    raise ValueError(
        f"easymode '{key}' ({', '.join(candidates)}) is published in a format octopi cannot run. "
        f"Supported features: {supported}"
    )


def _labels(feature: str) -> dict:
    return {feature.replace("_", "-"): 1}   # copick forbids underscores in object names


def _source(feature: str, tag: str, entry: dict) -> dict:
    return {
        "repo": EASYMODE_REPO_ID,
        "feature": feature,
        "version": tag,
        "weights": entry["weights"],
        "timestamp": str(entry.get("timestamp", "")),
        "license": "GPL-3.0 (easymode, Mart G. F. Last)",
    }


def _model_config(feature: str, tag: str, entry: dict) -> dict:
    return {
        "model": {
            "architecture": "EasymodeUNet",
            "easymode_arch": entry.get("arch", "unet-membrain-groupnorm"),
            "num_classes": 2,
            "dim_in": DIM_IN,
            "voxel_size": float(entry.get("apix", 10.0)),
        },
        "labels": _labels(feature),
        "source": dict(_source(feature, tag, entry), normalization=entry.get("normalization")),
    }


def _slab_model_config(feature: str, tag: str, entry: dict, metadata: dict, graph: dict) -> dict:
    """Model config for an Ais 3D slab network, from its .scnm metadata and converted layer spec."""
    problems = []
    if metadata.get("arch") != "ezm-3d":
        problems.append(f"architecture {metadata.get('arch')!r} (expected 'ezm-3d')")
    if metadata.get("normalization") != "global_mad":
        problems.append(f"normalization {metadata.get('normalization')!r} (expected 'global_mad')")
    input_layer = graph["layers"][0]
    if input_layer["ndim"] != 3 or input_layer["channels"] != 1:
        problems.append("a network that does not take single-channel 3D slabs")
    if problems:
        raise ValueError(f"easymode '{feature}' ({tag}) has " + " and ".join(problems)
                         + ", which octopi cannot run.")

    return {
        "model": {
            "architecture": "KerasGraphNet",
            "inference": "slab-3d",
            "num_classes": 2,
            "voxel_size": SLAB_INPUT_VOXEL_SIZE,
            "apix": float(metadata["apix"]),
            "model_depth": int(metadata["model_depth"]),
            "z_jitter": int(metadata.get("z_jitter", 0)),
            "tta": int(metadata.get("tta", 1)),
            "threshold": float(metadata.get("threshold", 0.5)),
            "normalization": metadata["normalization"],
            "graph": graph,
        },
        "labels": _labels(feature),
        "source": dict(_source(feature, tag, entry), arch=metadata["arch"]),
    }


def resolve_easymode(spec: str, cache_dir: str, registry: Optional[dict] = None) -> Tuple[str, str]:
    """Return local (weights.pth, config.yaml) paths for an easymode spec, converting if needed."""
    registry = registry if registry is not None else load_registry(cache_dir)
    feature, tag, entry = select_entry(registry, spec)

    out_dir = os.path.join(cache_dir, "easymode", feature, tag)
    weights_path = os.path.join(out_dir, "weights.pth")
    config_path = os.path.join(out_dir, "config.yaml")
    timestamp = str(entry.get("timestamp", ""))

    print(LICENSE_NOTICE)
    if os.path.exists(weights_path) and os.path.exists(config_path):
        cached = io.load_yaml(config_path) or {}
        if cached.get("source", {}).get("timestamp") == timestamp:
            return weights_path, config_path
        print(f"A newer easymode '{feature}' ({tag}) is available; updating the converted copy.")

    print(f"Fetching easymode '{feature}' ({tag}) from {EASYMODE_REPO_ID} and converting it to PyTorch...")
    # Download to a temporary directory: only the converted copy is kept, so the cache does not
    # hold the same network twice.
    with tempfile.TemporaryDirectory(dir=cache_dir) as tmp_dir:
        try:
            path = hf_hub_download(repo_id=EASYMODE_REPO_ID, filename=entry["weights"], local_dir=tmp_dir)
        except Exception as e:
            raise ValueError(
                f"Could not download '{entry['weights']}' from the Hugging Face Hub repo "
                f"'{EASYMODE_REPO_ID}'. Original error: {e}"
            ) from e
        if _family(tag, entry) == "h5":
            config = _model_config(feature, tag, entry)
            state = convert_h5(path, myEasymodeUNet().build_model(config["model"]))
        else:
            h5_path, metadata = read_scnm(path, tmp_dir)
            graph, state = convert_keras_h5(h5_path)
            config = _slab_model_config(feature, tag, entry, metadata, graph)

    os.makedirs(out_dir, exist_ok=True)
    tmp = weights_path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, weights_path)
    io.save_parameters_yaml(config, config_path)
    print(f"Converted weights cached at {weights_path}")
    return weights_path, config_path
