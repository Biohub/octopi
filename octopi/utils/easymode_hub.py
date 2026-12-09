"""Run pretrained easymode networks in octopi: '--model-weights easymode:<feature>[/<version>]'.

easymode (https://github.com/mgflast/easymode, Mart G. F. Last) publishes pretrained cryo-ET
segmentation networks as Keras files on the Hugging Face Hub. Those weights are licensed GPL-3.0
by their author, so octopi (MIT) never bundles or re-hosts them. Instead this module:

  1. reads easymode's model registry and downloads the requested .h5 from the author's repo,
  2. converts it to an octopi EasymodeUNet state dict on the user's machine (no TensorFlow),
  3. writes a matching octopi model config next to it in the local cache.

Only easymode's native 3D networks (.h5) are supported. Its other networks are packaged in the
Ais .scnm format, which this does not read.
"""
import os
from typing import Optional, Tuple

EASYMODE_REPO_ID = "mgflast/easymode-v2"
REGISTRY_FILENAME = "registry.json"
DIM_IN = 160  # easymode's training box size; a multiple of the network's total stride (32)

LICENSE_NOTICE = (
    "Note: easymode networks are by Mart G. F. Last (https://github.com/mgflast/easymode) and are "
    "licensed GPL-3.0. They are downloaded from the author's Hugging Face repo "
    f"({EASYMODE_REPO_ID}) and converted locally; octopi does not redistribute them. If you use "
    "them, please cite easymode: https://www.biorxiv.org/content/10.64898/2026.05.19.726344v1"
)


def _download(filename: str, cache_dir: str) -> str:
    from huggingface_hub import hf_hub_download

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
    import json

    with open(_download(REGISTRY_FILENAME, cache_dir)) as f:
        return json.load(f)


def supported_features(registry: dict) -> list:
    """Features with at least one native 3D (.h5) version."""
    return sorted(
        feat for feat, info in registry.items()
        if any(m.get("weights", "").endswith(".h5") for m in (info.get("models") or {}).values())
    )


def select_entry(registry: dict, spec: str) -> Tuple[str, str, dict]:
    """Pick (feature, version, registry entry) for a 'feature' or 'feature/version' spec.

    Without an explicit version this takes easymode's default if it is a .h5, otherwise the
    newest .h5 version.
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
        candidates = [default] + sorted(
            (t for t in models if t != default),
            key=lambda t: str(models[t].get("timestamp", "")), reverse=True,
        )

    for tag in candidates:
        entry = models.get(tag)
        if entry and entry.get("weights", "").endswith(".h5"):
            return key, tag, entry

    raise ValueError(
        f"easymode '{key}' ({', '.join(candidates)}) is only published in the Ais .scnm format, which "
        f"octopi cannot run. Features with native 3D networks: {supported}"
    )


def _model_config(feature: str, tag: str, entry: dict) -> dict:
    return {
        "model": {
            "architecture": "EasymodeUNet",
            "easymode_arch": entry.get("arch", "unet-membrain-groupnorm"),
            "num_classes": 2,
            "dim_in": DIM_IN,
            "voxel_size": float(entry.get("apix", 10.0)),
        },
        # copick forbids underscores in object names
        "labels": {feature.replace("_", "-"): 1},
        "source": {
            "repo": EASYMODE_REPO_ID,
            "feature": feature,
            "version": tag,
            "weights": entry["weights"],
            "timestamp": str(entry.get("timestamp", "")),
            "normalization": entry.get("normalization"),
            "license": "GPL-3.0 (easymode, Mart G. F. Last)",
        },
    }


def resolve_easymode(spec: str, cache_dir: str, registry: Optional[dict] = None) -> Tuple[str, str]:
    """Return local (weights.pth, config.yaml) paths for an easymode spec, converting if needed."""
    import torch
    from octopi.utils import io

    registry = registry if registry is not None else load_registry(cache_dir)
    feature, tag, entry = select_entry(registry, spec)

    out_dir = os.path.join(cache_dir, "easymode", feature, tag)
    weights_path = os.path.join(out_dir, "weights.pth")
    config_path = os.path.join(out_dir, "config.yaml")
    config = _model_config(feature, tag, entry)

    print(LICENSE_NOTICE)
    if os.path.exists(weights_path) and os.path.exists(config_path):
        cached = io.load_yaml(config_path) or {}
        if cached.get("source", {}).get("timestamp") == config["source"]["timestamp"]:
            return weights_path, config_path
        print(f"A newer easymode '{feature}' ({tag}) is available; updating the converted copy.")

    from octopi.models.EasymodeUNet import myEasymodeUNet
    from octopi.models.easymode_convert import convert_h5

    print(f"Fetching easymode '{feature}' ({tag}) from {EASYMODE_REPO_ID} and converting it to PyTorch...")
    import tempfile
    from huggingface_hub import hf_hub_download

    # Download the .h5 to a temporary directory: only the converted copy is kept, so the cache
    # does not hold the same ~500 MB network twice.
    model = myEasymodeUNet().build_model(config["model"])
    with tempfile.TemporaryDirectory(dir=cache_dir) as tmp_dir:
        try:
            h5_path = hf_hub_download(repo_id=EASYMODE_REPO_ID, filename=entry["weights"], local_dir=tmp_dir)
        except Exception as e:
            raise ValueError(
                f"Could not download '{entry['weights']}' from the Hugging Face Hub repo "
                f"'{EASYMODE_REPO_ID}'. Original error: {e}"
            ) from e
        state = convert_h5(h5_path, model)

    os.makedirs(out_dir, exist_ok=True)
    tmp = weights_path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, weights_path)
    io.save_parameters_yaml(config, config_path)
    print(f"Converted weights cached at {weights_path}")
    return weights_path, config_path
