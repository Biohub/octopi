from __future__ import annotations
from monai.inferers import sliding_window_inference
from typing import List, Optional, Union
from octopi.datasets import io as dataio
import torch, copick, gc, os, pprint
from copick_utils.io import writers
import torch.multiprocessing as mp
from contextlib import nullcontext
from dataclasses import dataclass
from octopi.models import common
from octopi.pytorch import tiled
from octopi.utils import io
from tqdm import tqdm
import numpy as np, time

from monai.transforms import (
    Compose, 
    NormalizeIntensity,
    EnsureChannelFirst,  
)

# For now let's suppress this warning.
import warnings
warnings.filterwarnings(
    "ignore",
    message=r"Using a non-tuple sequence for multidimensional indexing is deprecated.*",
    category=UserWarning,
)

# Single GPU Inference Support
class Predictor:
    def __init__(self,
                 config: str,
                 model_config: Union[str, List[str]],
                 model_weights: Union[str, List[str]],
                 sw_bs: int = 4,
                 overlap: float = 0.5,
                 ntta: Optional[int] = None,
                 device: Optional[str] = None,
                 rank: int = 0,
                 compile_model: bool = False,
        ):
        """
        Predictor class for single GPU inference with optional test-time augmentation (TTA) 

        Args:
            config (str): Path to the Copick project configuration file.
            model_config (Union[str, List[str]]): Path(s) to the model configuration file(s).
            model_weights (Union[str, List[str]]): Path(s) to the model weight file(s).
            ntta (int, optional): Number of test-time augmentations. Defaults to None: each model's
                own default (4 for octopi models; 2 for easymode networks, as in easymode).
            device (Optional[str], optional): Device to run inference on. Defaults to None, which selects 'cuda' if available.
            rank (int, optional): Rank of the current process for distributed inference. Defaults to 0.
        """

        # Resolve checkpoint aliases (e.g. "tomogram-boundary") against the HF Hub;
        # local paths pass through unchanged.
        from octopi.utils.hub import resolve_model_source
        model_weights, model_config = resolve_model_source(model_weights, model_config)

        # Open the Copick Project
        self.config = config
        self.root = copick.from_file(config)
        
        # Get the number of GPUs available
        num_gpus = torch.cuda.device_count()
        if num_gpus == 0:
            raise RuntimeError("No GPUs available.")

        # Determine if Model Soup is Enabled
        if isinstance(model_weights, str):
            model_weights = [model_weights]
        self.model_weights = model_weights

        # Handle Single Model Config or Multiple Model Configs
        if isinstance(model_config, str):
            model_config = [model_config] * len(model_weights)
        elif len(model_config) != len(model_weights):
            raise ValueError("Number of model configs must match number of model weights.")
        self.model_config = model_config
        self._configs = [io.load_yaml(c) for c in model_config]

        # Models with the same labels are averaged (a model soup); models with different labels
        # are each run and merged into one multi-label segmentation.
        self._plan_label_groups()
        self.apply_modelsoup = len(model_weights) > 1 and not self.multiclass
        # Pretrained networks with their own window geometry (easymode) go through tiled
        # inference; octopi models keep MONAI sliding-window inference.
        self._tiled = ['window' in cfg['model'] for cfg in self._configs]
        self.legacy = not self.multiclass and not any(self._tiled)

        # Initialize TTA if enabled
        self.ntta_requested = ntta
        self.ntta = self._clamp_ntta(ntta if ntta is not None else self._configs[0]['model'].get('ntta', 4), 'octopi')
        self.create_tta_augmentations() 

        # Sliding Window Inference Parameters
        self.sw_bs = sw_bs # sliding window batch size
        self.overlap = overlap # overlap between windows
        self.sw = None

        # Set the device
        self.device = device if device else torch.device('cuda')
        self.acc_device = self.device
        print(f'Using device: {self.device}')

        # Diagnostics
        self.rank = rank
        self.compile_model = compile_model

        # Load the model(s)
        self._load_models(model_config, model_weights)
    
        # Force CPU Assembly
        self._force_cpu_assembly = False
        self.voxel_spacing = None  # set by batch_predict; predict() assumes the models' own

    def _is_cuda_oom(self, e: BaseException) -> bool:
        msg = str(e).lower()
        return (
            isinstance(e, torch.cuda.OutOfMemoryError)
            or "cuda out of memory" in msg
        )

    def _set_cpu_assembly_mode(self, enabled: bool):
        self._force_cpu_assembly = enabled
        self.acc_device = torch.device("cpu") if enabled else self.device        

    def _clear_cuda(self):
        try:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        except Exception:
            pass
        gc.collect()        

    def _print(self, *args, **kwargs):
        if self.rank == 0:
            print(*args, **kwargs)        

    @staticmethod
    def _clamp_ntta(ntta: int, family: str) -> int:
        max_ntta = tiled.TTA_MAX.get(family, 8)
        if ntta < 2:
            return 1
        if ntta > max_ntta:
            print(f'[WARNING] ntta={ntta} is greater than max supported {max_ntta}. Setting ntta={max_ntta}.')
            return max_ntta
        return ntta

    def _model_name(self, i: int) -> str:
        src = self._configs[i].get('source') or {}
        if src.get('feature'):
            return f"easymode:{src['feature']}/{src.get('version', '')}".rstrip('/')
        return os.path.basename(str(self.model_weights[i]))

    def _plan_label_groups(self):
        """Group models by label set and number the merged output labels.

        Models whose ``labels`` are identical form one group, averaged like a model soup. With a
        single group the model labels are kept. With several groups, output labels are numbered
        1, 2, ... in the order the models (and, within a model, its labels) are listed.
        """
        keys, self._groups = [], []
        for i, cfg in enumerate(self._configs):
            labels = cfg.get('labels') or {}
            key = tuple(sorted(labels.items()))
            if key in keys:
                self._groups[keys.index(key)].append(i)
            else:
                keys.append(key)
                self._groups.append([i])
        self.multiclass = len(self._groups) > 1

        self.labels = {}
        self._label_maps = []  # per group: model class value -> output label
        for group in self._groups:
            labels = self._configs[group[0]].get('labels') or {}
            mapping = {}
            for name, value in sorted(labels.items(), key=lambda kv: kv[1]):
                if value == 0 or name == 'background':
                    continue
                if name in self.labels:
                    raise ValueError(
                        f"Label '{name}' is predicted by two models with different label sets "
                        f"({[self._model_name(i) for i in group]} and another). List models for the "
                        f"same target together only if they have identical labels (a model soup)."
                    )
                out = int(value) if not self.multiclass else len(self.labels) + 1
                self.labels[name] = out
                mapping[int(value)] = out
            self._label_maps.append(mapping)
        if self.labels and max(self.labels.values()) > 255:
            raise ValueError("A merged segmentation can hold at most 255 labels.")

    def _load_models(self, model_config: List[str], model_weights: List[str]):
        """Load a single model or multiple models for soup."""
        
        self.models = []
        # Tiled / multi-label inference runs one model at a time: models wait on the CPU and are
        # moved to the GPU while they run, unless all of them fit comfortably at once.
        stage = self.device if self.legacy else torch.device('cpu')
        for i, (config_path, weights_path) in enumerate(zip(model_config, model_weights)):

            # Load the Model Config and Model Builder
            current_modelconfig = io.load_yaml(config_path)
            model_builder = common.get_model(current_modelconfig['model']['architecture'])

            # Check if the weights file exists
            if not os.path.exists(weights_path):    
                raise ValueError(f"Model weights file does not exist: {weights_path}")
            
            # Create model
            model_builder.build_model(current_modelconfig['model'])
            model = model_builder.model
            
            # Load weights
            # state_dict = torch.load(weights_path, map_location=self.device, weights_only=True)
            state_dict = torch.load(weights_path, map_location=stage)
            model.load_state_dict(state_dict)
            model.to(stage)
            model.eval()

            if self.compile_model and self.device.type == "cuda":
                try:
                    model = torch.compile(model, mode="default")
                except Exception as e:
                    self._print(f"[WARNING] torch.compile failed ({e}); running uncompiled.")

            self.models.append(model)
        
        # For backward compatibility, also set self.model to the first model
        self.model = self.models[0]

        self._resident = self.legacy
        if not self.legacy and self.device.type == 'cuda':
            n_bytes = sum(p.numel() * p.element_size() for m in self.models for p in m.parameters())
            free, _ = torch.cuda.mem_get_info(self.device)  # free, not total: the GPU may be shared
            if n_bytes < 0.15 * free:
                try:
                    for m in self.models:
                        m.to(self.device)
                    self._resident = True
                except BaseException as e:
                    if not self._is_cuda_oom(e):
                        raise
                    for m in self.models:  # keep them on the CPU and move one at a time instead
                        m.to('cpu')
                    self._clear_cuda()

        # Set the Number of Classes and Input Dimensions - Assume All Models are the Same
        self.Nclass = current_modelconfig['model']['num_classes']     
        self.dim_in = current_modelconfig['model']['dim_in']
        self.input_dim = None
        # Pretrained networks (e.g. easymode) record the voxel size they were trained at.
        self.model_voxel_sizes = [cfg['model'].get('voxel_size') for cfg in self._configs]

        # Print a message if Model Soup is Enabled
        if self.multiclass:
            self._print(f'Multi-label segmentation: {len(self._groups)} targets from {len(self.models)} models. '
                        f'Output labels: {self.labels}')
            for group in self._groups:
                if len(group) > 1:
                    self._print(f'  Model soup for {list((self._configs[group[0]].get("labels") or {}))}: '
                                f'{[self._model_name(i) for i in group]}')
        elif self.apply_modelsoup:
            self._print(f'Model Soup is Enabled : {len(self.models)} models loaded for ensemble inference')
    
    @torch.inference_mode()
    def _run_single_model_inference(self, model, input_data, out_device: torch.device):
        """
        Always compute patches on self.device (cuda:rank),
        assemble output on out_device (cuda or cpu).
        """
        sw_device = self.device

        amp_ctx = (
            torch.amp.autocast(device_type="cuda", dtype=torch.float16)
            if sw_device.type == "cuda"
            else nullcontext()
        )

        with amp_ctx:
            return sliding_window_inference(
                inputs=input_data,
                roi_size=(self.dim_in, self.dim_in, self.dim_in),
                sw_batch_size=self.sw_bs,
                predictor=model,
                overlap=self.overlap,
                sw_device=sw_device,   # patch compute
                device=out_device,     # assembly
            )
                
    def _infer_adaptive(self, model, x):
        if x.device != self.device:
            x = x.to(self.device, non_blocking=True)

        if getattr(self, "_force_cpu_assembly", False):
            return self._run_single_model_inference(model, x, out_device=torch.device("cpu"))

        try:
            return self._run_single_model_inference(model, x, out_device=self.device)
        except BaseException as e:
            if not self._is_cuda_oom(e):
                raise
            self._clear_cuda()
            self._set_cpu_assembly_mode(True)
            return self._run_single_model_inference(model, x, out_device=torch.device("cpu"))

    @torch.inference_mode()
    def _apply_tta_single_model(self, model, single_sample):
        """Apply TTA to a single model and single sample.
        Returns averaged *logits* (NOT probabilities) on acc_device.
        """
        # Accumulate logits (not probs). Use float32 accumulator for stability.
        acc_logits = torch.zeros(
            (1, self.Nclass, *single_sample.shape[2:]),
            dtype=torch.float32,
            device=self.acc_device,
        )

        for tta_transform, inverse_transform in zip(self.tta_transforms, self.inverse_tta_transforms):
            # Apply transform
            aug_sample = tta_transform(single_sample)

            # Run inference; returns tensor of logits in same dtype as model outputs
            predictions = self._infer_adaptive(model, aug_sample)

            logits = predictions[0]  # shape [C, Z, Y, X] if model returns batch dim first
            # Move to acc_device if needed (keep float32 for accumulation)
            if logits.device.type == "cuda" and self.acc_device.type == "cpu":
                logits = logits.cpu()
            logits = logits.to(self.acc_device, dtype=torch.float32)

            # inverse-transform logits to original orientation
            inv_logits = inverse_transform(logits)

            # accumulate
            acc_logits[0] += inv_logits

            # cleanup
            del predictions, logits, inv_logits, aug_sample

        # average logits across TTA variants
        acc_logits = acc_logits / len(self.tta_transforms)

        return acc_logits[0]  # shape [Nclass, Z, Y, X]


    def _run_inference(self, input_data):
        """
        Main inference function that handles all combinations - Model Soup and/or TTA
        Now does LOGIT-LEVEL averaging across TTA and models, then softmax once.
        """
        if self.sw is not None:
            self.sw_bs = self.sw

        batch_size = input_data.shape[0]
        if not self.legacy:
            return [self._segment_volume(input_data[i, 0]) for i in range(batch_size)]
        results = []

        for sample_idx in range(batch_size):
            single_sample = input_data[sample_idx:sample_idx+1]

            # accumulate logits on acc_device, float32 for numeric stability
            acc_logits = torch.zeros(
                (self.Nclass, *single_sample.shape[2:]),
                dtype=torch.float32,
                device=self.acc_device,
            )

            # For each model: get averaged logits (over TTA) then add to accumulator
            for model in self.models:
                if self.ntta > 1:
                    model_logits = self._apply_tta_single_model(model, single_sample)
                else:
                    predictions = self._infer_adaptive(model, single_sample)
                    model_logits = predictions[0].to(self.acc_device, dtype=torch.float32)
                    del predictions

                # accumulate logits from this model
                acc_logits += model_logits
                del model_logits

            # average logits across models
            acc_logits = acc_logits / len(self.models)

            # convert averaged logits -> probabilities once
            probs = torch.softmax(acc_logits, dim=0)

            # discrete prediction
            discrete_pred = torch.argmax(probs, dim=0)
            results.append(discrete_pred)

            # cleanup
            del acc_logits, probs, discrete_pred

        return results

    # -----------------------------------------------------------------------------------------
    # Multi-label / tiled inference (easymode networks, or models for different targets)

    def _model_ntta(self, i: int) -> int:
        cfg = self._configs[i]['model']
        n = self.ntta_requested if self.ntta_requested is not None else cfg.get('ntta', 4)
        return self._clamp_ntta(n, cfg.get('tta', 'octopi'))

    def _acquire(self, i: int):
        model = self.models[i]
        if not self._resident:
            model.to(self.device)
        return model

    def _release(self, i: int):
        if not self._resident:
            self.models[i].to('cpu')
            if self.device.type == 'cuda':
                torch.cuda.empty_cache()

    def _choose_store(self, shape, extra_bytes_per_voxel: int):
        """Keep the full-size volumes (input, merged labels) on the GPU if they take less than
        40% of its free memory; otherwise on the host, moving one window at a time."""
        if self.device.type != 'cuda' or self._force_cpu_assembly:
            return torch.device('cpu')
        n = int(np.prod(shape))
        free, _ = torch.cuda.mem_get_info(self.device)
        need = n * (4 + 1 + extra_bytes_per_voxel)  # float32 input + uint8 labels
        return self.device if need < 0.4 * free else torch.device('cpu')

    def _xy_bin(self, i: int) -> float:
        """XY downsampling factor for networks that process XY at a coarser pixel size."""
        cfg = self._configs[i]['model']
        target = cfg.get('processing_voxel_size_xy')
        nominal = cfg.get('voxel_size')
        if not target or not nominal:
            return 1.0
        # A tomogram within the voxel-size tolerance is treated as if it were at the model's
        # voxel size (so resampling to the processing pixel size uses the nominal ratio).
        factor = float(target) / float(nominal)
        return 1.0 if abs(factor - 1.0) < 0.05 else factor

    def _tiled_probability(self, i, volume, normalizers, binned, sink, reset=None):
        """Run tiled model i over ``volume``; call ``sink(region, prob)`` with full-grid probabilities.

        A region can reach ``sink`` twice if a CUDA out-of-memory error forces a smaller window;
        ``reset()`` is called before that happens (see ``TiledRunner.run``)."""
        cfg = self._configs[i]['model']
        model = self._acquire(i)
        try:
            ops = tiled.tta_ops(cfg.get('tta', 'easymode-3d'), self._model_ntta(i))
            method = cfg.get('normalization')
            if method not in normalizers:
                normalizers[method] = tiled.Normalizer(method, volume)
            runner = tiled.TiledRunner(model, cfg['window'], self.device, self.sw_bs, ops)
            factor = self._xy_bin(i)
            if factor == 1.0:
                runner.run(volume, normalizers[method], lambda z, y, x, p: sink(
                    (slice(z, z + p.shape[0]), slice(y, y + p.shape[1]), slice(x, x + p.shape[2])), p),
                    reset)
                return
            nz, ny, nx = volume.shape
            out_yx = (max(1, int(round(ny / factor))), max(1, int(round(nx / factor))))
            if out_yx not in binned:
                binned[out_yx] = tiled.downsample_xy(volume, out_yx, self.device)
            small = binned[out_yx]
            prob = torch.zeros(small.shape, dtype=torch.float16, device=small.device)

            def to_small(z, y, x, p):
                prob[z:z + p.shape[0], y:y + p.shape[1], x:x + p.shape[2]] = p.to(prob.device, torch.float16)
            runner.run(small, normalizers[method], to_small)  # overwrites: replayed cores are harmless
            for z0 in range(0, nz, 16):
                up = tiled.upsample_xy(prob[z0:z0 + 16].to(self.device), (ny, nx)).clamp_(0, 1)
                sink((slice(z0, z0 + up.shape[0]), slice(None), slice(None)), up)
            del prob
        finally:
            self._release(i)

    @torch.inference_mode()  # the per-model logits are inference tensors, accumulated in place
    def _monai_probabilities(self, group, volume):
        """Class probabilities (C, Z, Y, X) of a group of octopi models (logits averaged, as in a soup)."""
        x = volume[None, None].to(self.device)
        acc = None
        for i in group:
            model = self._acquire(i)
            try:
                cfg = self._configs[i]['model']
                self.Nclass, self.dim_in = cfg['num_classes'], cfg['dim_in']
                self.ntta = self._model_ntta(i)
                self.create_tta_augmentations()
                if self.ntta > 1:
                    logits = self._apply_tta_single_model(model, x)
                else:
                    logits = self._infer_adaptive(model, x)[0].to(self.acc_device, dtype=torch.float32)
            finally:
                self._release(i)
            acc = logits if acc is None else acc.add_(logits)
        del x
        return torch.softmax(acc / len(group), dim=0)

    def _segment_volume(self, volume: torch.Tensor) -> torch.Tensor:
        """Segment one (Z, Y, X) volume: each label group runs in turn and is merged into a label
        map. A voxel takes the label of the first group (in model order) that claims it (single-class
        networks: probability > 0.5; multi-class octopi models: argmax is not background);
        unclaimed voxels are background."""
        soup_groups = any(len(g) > 1 for g in self._groups)
        store = self._choose_store(volume.shape, 6 if soup_groups else 0)  # soup: float32 sum + float16 model
        volume = volume.to(store, dtype=torch.float32)
        merger = tiled.LabelMerger(volume.shape, store)
        normalizers, binned = {}, {}

        for g, group in enumerate(self._groups):
            mapping = self._label_maps[g]
            t0 = time.time()
            if all(self._tiled[i] for i in group):
                (label,) = mapping.values()
                if len(group) == 1:
                    self._tiled_probability(group[0], volume, normalizers, binned,
                                            lambda r, p: merger.update_binary(r, p, label),
                                            reset=lambda: merger.revert(label))
                else:
                    # Each model writes its own buffer (overwriting, so a run restarted after an
                    # out-of-memory error cannot count a region twice), added to the sum once done.
                    acc = torch.zeros(volume.shape, dtype=torch.float32, device=store)
                    cur = torch.zeros(volume.shape, dtype=torch.float16, device=store)

                    def put(r, p):
                        cur[r] = p.to(store, torch.float16)
                    for i in group:
                        self._tiled_probability(i, volume, normalizers, binned, put)
                        for z0 in range(0, acc.shape[0], 16):
                            acc[z0:z0 + 16] += cur[z0:z0 + 16]
                    del cur
                    acc /= len(group)
                    for z0 in range(0, acc.shape[0], 16):
                        r = (slice(z0, z0 + 16), slice(None), slice(None))
                        merger.update_binary(r, acc[r], label)
                    del acc
            elif not any(self._tiled[i] for i in group):
                probs = self._monai_probabilities(group, volume)
                lut = torch.zeros(probs.shape[0], dtype=torch.uint8)
                for value, out in mapping.items():
                    lut[value] = out
                lut = lut.to(probs.device)
                for z0 in range(0, probs.shape[1], 16):
                    p = probs[:, z0:z0 + 16]
                    fg, idx = p[1:].max(dim=0)
                    r = (slice(z0, z0 + p.shape[1]), slice(None), slice(None))
                    merger.update(r, fg > p[0], lut[idx + 1])
                del probs
            else:
                raise ValueError(
                    f"Models {[self._model_name(i) for i in group]} predict the same labels but mix "
                    f"easymode and octopi networks; a model soup must use one kind."
                )
            self._print(f'  {[self._model_name(i) for i in group]}: {time.time() - t0:.1f} s')
        del binned, normalizers
        return merger.labels

    def predict(self, input_data):
        """Run Prediction from an Input Tomogram.
        Args:
            input_data (torch.Tensor or np.ndarray): Input tomogram of shape [Z, Y, X]
        Returns:
            Predicted segmentation mask of shape [Z, Y, X]
        """
        
        is_numpy = False
        if isinstance(input_data, np.ndarray):
            is_numpy = True
            input_data = torch.from_numpy(input_data)

        pre_transforms = Compose([
            EnsureChannelFirst(channel_dim="no_channel"),
            NormalizeIntensity(),
        ])
        input_data = pre_transforms(input_data)

        input_data = input_data.unsqueeze(0)
        if self.legacy:
            input_data = input_data.to(self.device)

        try:
            pred = self._run_inference(input_data)[0]
        except BaseException as e:
            if not self._is_cuda_oom(e):
                raise
            print('[WARNING] CUDA out of memory. Falling back to CPU assembly/averaging.')
            self._clear_cuda()
            self._set_cpu_assembly_mode(True)  
            pred = self._run_inference(input_data)[0]

        if is_numpy:
            pred = pred.cpu().numpy()
        return pred

    def batch_predict(
        self, 
        num_tomos_per_batch: int = 1, 
        runIDs: Optional[List[str]] = None,
        voxel_spacing: float = 10,
        tomo_algorithm: str = 'denoised', 
        name: str = 'predict',
        userid: str = 'octopi',
        sessionid: str = '1' ):
        """
        Run inference on tomograms in batches.
        
        Parameters:
        - num_tomos_per_batch: Number of tomograms to process per batch.
        - runIDs: List of run IDs to process. If None, all runs are processed.
        - voxel_spacing: Voxel spacing for the tomograms.
        - tomo_algorithm: Tomography algorithm to use.
        - name: Name of the segmentation.
        - userid: User ID for the segmentation.
        - sessionid: Session ID for the segmentation.
        """
        
        # If runIDs are not provided, load all runs
        if runIDs is None:
            runIDs = [run.name for run in self.root.runs if run.get_voxel_spacing(voxel_spacing) is not None]
            skippedRunIDs = [run.name for run in self.root.runs if run.get_voxel_spacing(voxel_spacing) is None]

            if skippedRunIDs:
                self._print(f"Warning: skipping runs with no voxel spacing {voxel_spacing}: {skippedRunIDs}")

        # Pretrained networks declare the voxel size they were trained at: tomograms within the
        # tolerance are used as they are, anything further off is refused before any GPU work.
        for i, mvs in enumerate(self.model_voxel_sizes):
            tiled.check_voxel_size(voxel_spacing, mvs, self._model_name(i))
        self.voxel_spacing = float(voxel_spacing)

        # Create Dataloader for the Copick Config and RunIDs
        self.test_loader, self.test_dataset = dataio.create_predict_dataloader(
            self.config, voxel_spacing, tomo_algorithm, runIDs, num_tomos_per_batch
        )

        # Save the inference parameters
        seg_info = [name, userid, sessionid]
        if self.rank == 0: self.save_parameters(tomo_algorithm, voxel_spacing, seg_info)

        # Determine Input Crop Size.
        if self.input_dim is None:
            self.input_dim = dataio.get_input_dimensions(self.test_dataset, self.dim_in)
        
        # Main Loop for Inference
        t_read = time.time()
        for data in tqdm(self.test_loader, desc=f"Segmenting Tomograms on GPU: {self.device}"):
            t_seg = time.time()

            # Run inference on the tomogram (the tiled path decides itself where the volume lives)
            tomogram = data['image'].to(self.device) if self.legacy else data['image']
            try:
                preds = self._run_inference(tomogram)
            except BaseException as e:
                # If the error is not a CUDA out-of-memory error, re-raise it
                if not self._is_cuda_oom(e):
                    raise e
                print('[WARNING] CUDA out of memory. Falling back to CPU.')
                self._clear_cuda()
                self._set_cpu_assembly_mode(True) 
                preds = self._run_inference(tomogram)
            
            # Write the Prediction to the corresponding runs
            t_write = time.time()
            for i in range(len(preds)):
                pred = preds[i].cpu().numpy()
                run = self.root.get_run(data['runid'][i])
                writers.segmentation(
                    run, pred,
                    userid, name, sessionid,
                    voxel_spacing
                )
            if not self.legacy:
                self._print(f"{list(data['runid'])}: read {t_seg - t_read:.1f} s, segment {t_write - t_seg:.1f} s, "
                            f"write {time.time() - t_write:.1f} s")
            t_read = time.time()

        # Print completion message
        if self.device.type == 'cuda':
            peak = tiled.peak_memory_allocated(self.device) / 1024**3
            self._print(f'Peak GPU memory allocated on {self.device}: {peak:.2f} GB')
        if self.rank == 0: print('✅ Predictions Complete!')

    def create_tta_augmentations(self):
        """7TTA: identity + rot90/180/270 in (Y,X) plane + flip X/Y/Z.
        Assumes:
        input  is 5D  [B,C,Z,Y,X]
        logits is 4D  [C,Z,Y,X]  (after predictions[0])
        """

        # Forward transforms on 5D input [B,C,Z,Y,X]
        self.tta_transforms = [
            lambda x: x,                                         # 1. Identity
            lambda x: torch.rot90(x, k=2, dims=(3, 4)),        # 2. 180° XY  (most distinct rotation)
            lambda x: torch.flip(x, dims=(2,)),                 # 3. Flip Z   (new transform type)
            lambda x: torch.flip(x, dims=(4,)),                 # 4. Flip X
            lambda x: torch.flip(x, dims=(3,)),                 # 5. Flip Y
            lambda x: torch.rot90(x, k=1, dims=(3, 4)),        # 6. 90° XY
            lambda x: torch.rot90(x, k=3, dims=(3, 4)),        # 7. 270° XY
            lambda x: torch.flip(x, dims=(2, 3, 4)),           # 8. Flip X+Y+Z
        ]

        # Inverse transforms on 4D logits [C,Z,Y,X]
        self.inverse_tta_transforms = [
            lambda x: x,                                         # 1. Identity
            lambda x: torch.rot90(x, k=-2, dims=(2, 3)),       # 2. Inverse 180° XY
            lambda x: torch.flip(x, dims=(1,)),                 # 3. Inverse flip Z
            lambda x: torch.flip(x, dims=(3,)),                 # 4. Inverse flip X
            lambda x: torch.flip(x, dims=(2,)),                 # 5. Inverse flip Y
            lambda x: torch.rot90(x, k=-1, dims=(2, 3)),       # 6. Inverse 90° XY
            lambda x: torch.rot90(x, k=-3, dims=(2, 3)),       # 7. Inverse 270° XY
            lambda x: torch.flip(x, dims=(1, 2, 3)),           # 8. Inverse flip X+Y+Z
        ]

        # Restrict to ntta if needed
        self.tta_transforms = self.tta_transforms[:self.ntta]
        self.inverse_tta_transforms = self.inverse_tta_transforms[:self.ntta]

    def save_parameters(self, 
        tomo_algorithm: str, 
        voxel_size: float, 
        seg_info: List[str]
    ):
        """
        Save inference parameters to a YAML file for record-keeping and reproducibility.
        """

        # Load the model config
        model_config = io.load_yaml(self.model_config[0])

        # Create parameters dictionary
        params = {
            "inputs": {
                "config": self.config,
                "tomo_alg": tomo_algorithm,
                "voxel_size": voxel_size
            },
            'labels': self.labels if not self.legacy else model_config['labels'],
            'model': {
                'configs': self.model_config,
                'weights': self.model_weights
            },
            'parameters': {
                'sw_bs': self.sw_bs,
                'overlap': self.overlap,
                'ntta': self.ntta if self.legacy else [self._model_ntta(i) for i in range(len(self.models))]
            },
            "outputs": {
                "seg_name": seg_info[0],
                "seg_user_id": seg_info[1],
                "seg_session_id": seg_info[2]
            }
        }

        # Print the parameters
        print(f"\nParameters for Inference (Segment Prediction):")
        pprint.pprint(params); print()

        # Save to YAML file
        overlay_root = io.remove_prefix(self.root.config.overlay_root)
        basepath = os.path.join(overlay_root, 'logs')
        os.makedirs(basepath, exist_ok=True)
        output_path = os.path.join(
            basepath,
            f'segment-{seg_info[1]}_{seg_info[2]}_{seg_info[0]}.yaml')
        io.save_parameters_yaml(params, output_path)

#########################################################################################################
# Multi-GPU Inference Support

@dataclass
class _JobSpec:
    config: str
    model_config: Union[str, List[str]]
    model_weights: Union[str, List[str]]
    sw_bs: int
    overlap: float
    ntta: Optional[int]
    compile_model: bool

    runIDs: List[str]
    num_tomos_per_batch: int
    tomo_algorithm: str
    voxel_spacing: float
    name: str
    userid: str
    sessionid: str


def _shard_round_robin(runIDs: List[str], n: int) -> List[List[str]]:
    """Evenly distribute runIDs across n shards."""
    shards = [[] for _ in range(n)]
    for i, rid in enumerate(runIDs):
        shards[i % n].append(rid)
    return shards


def _worker_process(
    local_rank: int,
    job: _JobSpec,
):
    """
    One process per GPU.
    local_rank is 0..(world_size-1) and we map it to cuda:{local_rank}.
    """
    # IMPORTANT for multi-process CUDA
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    # Optional: reduce CPU thread oversubscription in each process
    # especially on HPC nodes.
    torch.set_num_threads(max(1, (os.cpu_count() or 1) // max(1, torch.cuda.device_count())))

    predictor = Predictor(
        config=job.config,
        model_config=job.model_config,
        model_weights=job.model_weights,
        sw_bs=job.sw_bs,
        overlap=job.overlap,
        ntta=job.ntta,
        device=device,
        rank=local_rank,
        compile_model=job.compile_model,
    )

    # Run inference on this shard only
    if job.runIDs:
        predictor.batch_predict(
            num_tomos_per_batch=job.num_tomos_per_batch,
            runIDs=job.runIDs,
            voxel_spacing=job.voxel_spacing,
            tomo_algorithm=job.tomo_algorithm,
            name=job.name,
            userid=job.userid,
            sessionid=job.sessionid,
        )

# mp.spawn passes (rank, *args). We need job per rank.
# Easiest: pass list and index by rank.
def _spawn_entry(rank: int, jobs_list: List[_JobSpec]):
    _worker_process(rank, jobs_list[rank])

class MultiGpuPredictor:
    """
    Wrapper that mirrors Predictor's batch_predict API, but distributes work across GPUs
    using one process per GPU.
    """

    def __init__(
        self,
        config: str,
        model_config: Union[str, List[str]],
        model_weights: Union[str, List[str]],
        sw_bs: int = 4,
        overlap: float = 0.5,
        ntta: Optional[int] = None,
        device: Optional[str] = None,  # ignored; we choose per-process cuda device
        compile_model: bool = False,
    ):
        # Resolve checkpoint aliases once here so every spawned worker process
        # receives already-local paths instead of racing to download from the Hub.
        from octopi.utils.hub import resolve_model_source
        model_weights, model_config = resolve_model_source(model_weights, model_config)

        self.config = config
        self.root = copick.from_file(config)
        self.model_config = model_config
        self.model_weights = model_weights
        self.ntta = ntta

        self.sw_bs = sw_bs
        self.overlap = overlap
        self.compile_model = compile_model

    def batch_predict(
        self,
        runIDs: List[str],
        num_tomos_per_batch: int = 1,
        tomo_algorithm: str = "denoised",
        voxel_spacing: float = 10.0,
        name: str = "predict",
        userid: str = "octopi",
        sessionid: str = "1",
    ):
        # If only one GPU, just run single process path.
        world_size = torch.cuda.device_count()
        if world_size < 1:
            raise RuntimeError("No CUDA GPUs available.")

        # If runIDs are not provided, load all runs
        if runIDs is None:
            runIDs = [run.name for run in self.root.runs if run.get_voxel_spacing(voxel_spacing) is not None]
            skippedRunIDs = [run.name for run in self.root.runs if run.get_voxel_spacing(voxel_spacing) is None]

            if skippedRunIDs:
                print(f"Warning: skipping runs with no voxel spacing {voxel_spacing}: {skippedRunIDs}")              
            
        # Single GPU fallback: just instantiate and run normally
        if world_size == 1:
            predictor = Predictor(
                config=self.config,
                model_config=self.model_config,
                model_weights=self.model_weights,
                sw_bs=self.sw_bs,
                overlap=self.overlap,
                ntta=self.ntta,
                device=torch.device("cuda:0"),
                compile_model=self.compile_model,
            )
            predictor.batch_predict(
                num_tomos_per_batch=num_tomos_per_batch,
                runIDs=runIDs,
                voxel_spacing=voxel_spacing,
                tomo_algorithm=tomo_algorithm,
                name=name,
                userid=userid,
                sessionid=sessionid,
            )          
            return
                
        # Each process gets the same job spec except runIDs shard differs.
        jobs = []
        shards = _shard_round_robin(runIDs, world_size)       
        for shard in shards:
            jobs.append(
                _JobSpec(
                    config=self.config,
                    model_config=self.model_config,
                    model_weights=self.model_weights,
                    ntta=self.ntta,
                    sw_bs=self.sw_bs,
                    overlap=self.overlap,
                    compile_model=self.compile_model,
                    runIDs=shard,
                    num_tomos_per_batch=num_tomos_per_batch,
                    tomo_algorithm=tomo_algorithm,
                    voxel_spacing=voxel_spacing,
                    name=name,
                    userid=userid,
                    sessionid=sessionid,
                )
            )

        # IMPORTANT: use spawn (not fork) for CUDA safety
        mp.spawn(_spawn_entry, args=(jobs,), nprocs=world_size, join=True)

        print('✅ Segmentations Complete!')