"""Run pretrained easymode networks in octopi: '--model-weights easymode:<feature>[/<version>]'.

easymode (https://github.com/mgflast/easymode, Mart G. F. Last) publishes pretrained cryo-ET
segmentation networks as Keras files on the Hugging Face Hub. Those weights are licensed GPL-3.0
by their author, so octopi (MIT) never bundles or re-hosts them. Instead this module:

  1. reads easymode's model registry and downloads the requested network from the author's repo,
  2. converts it to a PyTorch state dict on the user's machine (no TensorFlow),
  3. writes a matching octopi model config next to it in the local cache.

Two kinds of easymode networks exist and both are supported:

* native 3D networks (``.h5``, e.g. ribosome/microtubule/tric ``sv3-3d``), run with
  ``octopi.models.EasymodeUNet``;
* networks packaged in the Ais ``.scnm`` format (2.5D ``ezm-2d`` and 3D-slab ``ezm-3d`` U-Nets, e.g.
  membrane, mitochondrion, cytoplasm, atp_synthase), run with ``octopi.models.EasymodeAis``.

The model config records what octopi needs to reproduce easymode's own preprocessing and tiling:
the tomogram voxel size the network expects, the XY pixel size it processes at, its input
normalization, its window geometry (``window``) and its test-time augmentation set.
"""
import os
from typing import Optional, Tuple

EASYMODE_REPO_ID = "mgflast/easymode-v2"
REGISTRY_FILENAME = "registry.json"
DIM_IN = 160  # easymode's training box size; a multiple of the network's total stride (32)
# Bump when the generated model config changes, so cached configs are rewritten (weights are kept).
CONFIG_FORMAT = 3
# Voxel size (A) of the tomograms easymode networks are meant for. Ais networks process XY at
# their own 'apix' (10-50 A) but take Z slices at the tomogram's spacing, which is ~10 A.
EASYMODE_TOMO_VOXEL_SIZE = 10.0

LICENSE_NOTICE = (
    "Note: easymode networks are by Mart G. F. Last (https://github.com/mgflast/easymode) and are "
    "licensed GPL-3.0. They are downloaded from the author's Hugging Face repo "
    f"({EASYMODE_REPO_ID}) and converted locally; octopi does not redistribute them. If you use "
    "them, please cite easymode: https://www.biorxiv.org/content/10.64898/2026.05.19.726344v1"
)


def _publish(path: str, write) -> None:
    """Write ``path`` via ``write(tmp_path)`` and an atomic rename.

    Concurrent jobs (e.g. a SLURM array resolving the same uncached network) each write their own
    temporary file, so none can see a partial file or rename another job's file away. They all
    produce the same content, so whichever rename lands last wins harmlessly.
    """
    import uuid

    # A unique name rather than tempfile.mkstemp, whose 0600 mode would hide a shared cache from
    # the rest of the group: the file is created by ``write`` with the usual umask.
    tmp = f"{path}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    try:
        write(tmp)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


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


SUPPORTED_FORMATS = (".h5", ".scnm")


def _runnable(entry: Optional[dict]) -> bool:
    return bool(entry) and entry.get("weights", "").endswith(SUPPORTED_FORMATS)


def supported_features(registry: dict) -> list:
    """Features with at least one version octopi can run (.h5 or .scnm)."""
    return sorted(
        feat for feat, info in registry.items()
        if any(_runnable(m) for m in (info.get("models") or {}).values())
    )


def label_name(feature: str) -> str:
    """CoPick object names cannot contain underscores: 'atp_synthase' -> 'atp-synthase'."""
    return feature.replace("_", "-")


def select_entry(registry: dict, spec: str) -> Tuple[str, str, dict]:
    """Pick (feature, version, registry entry) for a 'feature' or 'feature/version' spec.

    Without an explicit version this takes easymode's default, else the newest runnable version.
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
        if _runnable(entry):
            return key, tag, entry

    formats = sorted({os.path.splitext(models[t].get("weights", ""))[1] for t in candidates if t in models})
    raise ValueError(
        f"easymode '{key}' ({', '.join(candidates)}) is only published as {formats}, which octopi "
        f"cannot run. Supported features: {supported}"
    )


def _source(feature: str, tag: str, entry: dict) -> dict:
    return {
        "repo": EASYMODE_REPO_ID,
        "feature": feature,
        "version": tag,
        "weights": entry["weights"],
        "timestamp": str(entry.get("timestamp", "")),
        "format": CONFIG_FORMAT,
        "license": "GPL-3.0 (easymode, Mart G. F. Last)",
    }


def _model_config(feature: str, tag: str, entry: dict) -> dict:
    """octopi model config for a native 3D easymode network (.h5)."""
    # easymode segments with (Z, Y, X) tiles of 160x256x256 and keeps the central part of each
    # tile, discarding 32 voxels on every side; it takes 2 test-time augmentations by default.
    margin = 32
    return {
        "model": {
            "architecture": "EasymodeUNet",
            "easymode_arch": entry.get("arch", "unet-membrain-groupnorm"),
            "num_classes": 2,
            "dim_in": DIM_IN,
            "voxel_size": float(entry.get("apix", EASYMODE_TOMO_VOXEL_SIZE)),
            "normalization": entry.get("normalization", "global_std"),
            "window": {
                "roi": [160, 256, 256],
                "margin_lo": [margin] * 3,
                "margin_hi": [margin] * 3,
                "multiple": [32, 32, 32],
                "fixed": [False, False, False],
            },
            "tta": "easymode-3d",
            "ntta": 2,
        },
        "labels": {label_name(feature): 1},
        "source": _source(feature, tag, entry),
    }


def _xy_pool_factor(graph: dict) -> int:
    """Total XY downsampling of a parsed Keras graph (window XY sizes must be a multiple of it)."""
    f = 1
    for layer in graph["layers"]:
        if layer["type"].startswith("MaxPooling"):
            f *= int(layer["pool"][0])
    return f


def _scnm_model_config(feature: str, tag: str, entry: dict, meta: dict, graph: dict) -> dict:
    """octopi model config for an easymode network packaged as an Ais .scnm."""
    depth = int(meta.get("model_depth", 1))
    xy_multiple = _xy_pool_factor(graph)
    if len(graph["input_shape"]) == 4:  # (Y, X, Z, 1): a 3D network emitting a Z slab
        layout = "slab"
        # Each slab contributes its central `stride` slices: half the depth, but no more than the
        # output positions the network was trained on (centre +- z_jitter/2).
        jitter_half = int(meta.get("z_jitter", 0)) // 2
        stride = depth // 2 if jitter_half <= 0 else min(depth // 2, 2 * jitter_half)
        stride = max(1, min(stride, depth))
        z_lo = (depth - stride) // 2
        z_hi = depth - z_lo - stride
        roi_z, fixed_z = depth, True
        roi_xy = 512  # Ais' default XY tile for slab networks
    else:  # (Y, X, depth): a 2D network with `depth` slices as channels, predicting the centre one
        layout = "2.5d"
        z_lo = depth // 2
        z_hi = depth - z_lo - 1
        roi_z, fixed_z = 64, False  # any window depth works; only the cost per window changes
        roi_xy = 1024  # Ais runs 2.5D networks on whole slices; large tiles stay close to that
    margin_xy = 64  # discarded XY border per side, as in Ais
    return {
        "model": {
            "architecture": "EasymodeAis",
            "layout": layout,
            "depth": depth,
            "num_classes": 2,
            "dim_in": roi_xy,
            "voxel_size": EASYMODE_TOMO_VOXEL_SIZE,
            "processing_voxel_size_xy": float(meta.get("apix", EASYMODE_TOMO_VOXEL_SIZE)),
            "normalization": meta.get("normalization") or "slice",
            "window": {
                "roi": [roi_z, roi_xy, roi_xy],
                "margin_lo": [z_lo, margin_xy, margin_xy],
                "margin_hi": [z_hi, margin_xy, margin_xy],
                "multiple": [1, xy_multiple, xy_multiple],
                "fixed": [fixed_z, False, False],
            },
            "tta": "ais",
            "ntta": 2,  # easymode's default ('easymode segment --tta 2')
            "graph": graph,
        },
        "labels": {label_name(feature): 1},
        "source": dict(_source(feature, tag, entry), arch=meta.get("arch"), title=meta.get("title")),
    }


def read_scnm(path: str, out_dir: str):
    """Unpack an Ais .scnm (tar of '<title>_weights.h5' + '<title>_metadata.json') safely.

    Returns (h5_path, metadata dict). Only those two regular files are extracted, by name, so a
    crafted archive cannot write elsewhere.
    """
    import json
    import tarfile

    with tarfile.open(path, "r") as tar:
        members = [m for m in tar.getmembers() if m.isfile()]
        weights = [m for m in members if m.name.endswith("_weights.h5")]
        metas = [m for m in members if m.name.endswith("_metadata.json")]
        if len(weights) != 1 or len(metas) != 1:
            raise ValueError(f"{path} is not an Ais .scnm (expected one *_weights.h5 and one *_metadata.json).")
        meta = json.load(tar.extractfile(metas[0]))
        h5_path = os.path.join(out_dir, "weights.h5")
        with tar.extractfile(weights[0]) as src, open(h5_path, "wb") as dst:
            while True:
                buf = src.read(1 << 24)
                if not buf:
                    break
                dst.write(buf)
    return h5_path, meta


def _convert(entry: dict, feature: str, tag: str, cache_dir: str):
    """Download one easymode network to a temporary directory and convert it.

    Returns (state_dict, model config). Only the converted copy is kept, so the cache does not
    hold the same network twice.
    """
    import tempfile
    import h5py
    from huggingface_hub import hf_hub_download

    with tempfile.TemporaryDirectory(dir=cache_dir) as tmp_dir:
        try:
            path = hf_hub_download(repo_id=EASYMODE_REPO_ID, filename=entry["weights"], local_dir=tmp_dir)
        except Exception as e:
            raise ValueError(
                f"Could not download '{entry['weights']}' from the Hugging Face Hub repo "
                f"'{EASYMODE_REPO_ID}'. Original error: {e}"
            ) from e

        if entry["weights"].endswith(".h5"):
            from octopi.models.EasymodeUNet import myEasymodeUNet
            from octopi.models.easymode_convert import convert_h5

            config = _model_config(feature, tag, entry)
            model = myEasymodeUNet().build_model(config["model"])
            return convert_h5(path, model), config

        from octopi.models.EasymodeAis import myEasymodeAis, parse_keras_graph, convert_scnm

        h5_path, meta = read_scnm(path, tmp_dir)
        with h5py.File(h5_path, "r") as f:
            if "model_config" not in f.attrs:
                raise ValueError(f"{entry['weights']}: the network file has no model description.")
            graph = parse_keras_graph(f.attrs["model_config"])
        config = _scnm_model_config(feature, tag, entry, meta, graph)
        model = myEasymodeAis().build_model(config["model"])
        return convert_scnm(h5_path, model), config


def resolve_easymode(spec: str, cache_dir: str, registry: Optional[dict] = None) -> Tuple[str, str]:
    """Return local (weights.pth, config.yaml) paths for an easymode spec, converting if needed."""
    import torch
    from octopi.utils import io

    registry = registry if registry is not None else load_registry(cache_dir)
    feature, tag, entry = select_entry(registry, spec)

    out_dir = os.path.join(cache_dir, "easymode", feature, tag)
    weights_path = os.path.join(out_dir, "weights.pth")
    config_path = os.path.join(out_dir, "config.yaml")
    timestamp = str(entry.get("timestamp", ""))

    print(LICENSE_NOTICE)
    if os.path.exists(weights_path) and os.path.exists(config_path):
        cached = (io.load_yaml(config_path) or {}).get("source", {})
        if cached.get("timestamp") == timestamp and cached.get("format") == CONFIG_FORMAT:
            return weights_path, config_path
        if cached.get("timestamp") == timestamp and entry["weights"].endswith(".h5"):
            # same weights, older octopi config: rewrite the config only
            print(f"Updating the cached octopi config for easymode '{feature}' ({tag}).")
            _publish(config_path, lambda tmp: io.save_parameters_yaml(_model_config(feature, tag, entry), tmp))
            return weights_path, config_path
        if cached.get("timestamp") != timestamp:
            print(f"A newer easymode '{feature}' ({tag}) is available; updating the converted copy.")

    print(f"Fetching easymode '{feature}' ({tag}) from {EASYMODE_REPO_ID} and converting it to PyTorch...")
    state, config = _convert(entry, feature, tag, cache_dir)

    os.makedirs(out_dir, exist_ok=True)
    # Weights first: a reader trusts the cache only once config.yaml carries the new timestamp.
    _publish(weights_path, lambda tmp: torch.save(state, tmp))
    _publish(config_path, lambda tmp: io.save_parameters_yaml(config, tmp))
    print(f"Converted weights cached at {weights_path}")
    return weights_path, config_path
