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
from octopi.pytorch import slab_inference
from octopi.utils import io
from tqdm import tqdm
import numpy as np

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
            ntta (int, optional): Number of test-time augmentations. Defaults to the model's own
                setting for easymode slab networks, otherwise 4.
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
        self.apply_modelsoup = len(model_weights) > 1
        self.model_weights = model_weights

        # Sliding Window Inference Parameters
        self.sw_bs = sw_bs # sliding window batch size
        self.overlap = overlap # overlap between windows
        self.sw = None

        # Set the device
        self.device = device if device else torch.device('cuda')
        self.acc_device = self.device
        print(f'Using device: {self.device}')

        # Handle Single Model Config or Multiple Model Configs
        if isinstance(model_config, str):
            model_config = [model_config] * len(model_weights)
        elif len(model_config) != len(model_weights):
            raise ValueError("Number of model configs must match number of model weights.")
        self.model_config = model_config            

        # Diagnostics
        self.rank = rank
        self.compile_model = compile_model

        # Load the model(s)
        self._load_models(model_config, model_weights)

        # Initialize TTA if enabled
        if ntta is None:
            ntta = self.slab['tta'] if self.slab else 4
        max_ntta = 8
        self.ntta = ntta
        if self.ntta < 2:
            self.ntta = 1
        elif self.ntta > max_ntta:
            print(f'[WARNING] ntta={ntta} is greater than max supported {max_ntta}. Setting ntta={max_ntta}.')
            self.ntta = max_ntta
        self.create_tta_augmentations()

        # Force CPU Assembly
        self._force_cpu_assembly = False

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

    def _load_models(self, model_config: List[str], model_weights: List[str]):
        """Load a single model or multiple models for soup."""
        
        configs = [io.load_yaml(path) for path in model_config]

        # easymode (Ais) slab networks run through their own tiling (octopi.pytorch.slab_inference)
        # and output a probability rather than logits, so they cannot be averaged with other models.
        is_slab = [cfg['model'].get('inference') == 'slab-3d' for cfg in configs]
        if any(is_slab) and len(configs) > 1:
            raise ValueError("easymode slab networks cannot be ensembled (model soup): pass a single model.")
        self.slab = configs[0]['model'] if is_slab[0] else None

        self.models = []
        for current_modelconfig, weights_path in zip(configs, model_weights):

            # Load the Model Builder
            model_builder = common.get_model(current_modelconfig['model']['architecture'])

            # Check if the weights file exists
            if not os.path.exists(weights_path):    
                raise ValueError(f"Model weights file does not exist: {weights_path}")
            
            # Create model
            model_builder.build_model(current_modelconfig['model'])
            model = model_builder.model
            
            # Load weights
            # state_dict = torch.load(weights_path, map_location=self.device, weights_only=True)
            state_dict = torch.load(weights_path, map_location=self.device)
            model.load_state_dict(state_dict)
            model.to(self.device)
            model.eval()

            if self.compile_model and self.device.type == "cuda":
                try:
                    model = torch.compile(model, mode="default")
                except Exception as e:
                    self._print(f"[WARNING] torch.compile failed ({e}); running uncompiled.")

            self.models.append(model)
        
        # For backward compatibility, also set self.model to the first model
        self.model = self.models[0]

        # Set the Number of Classes and Input Dimensions - Assume All Models are the Same
        self.Nclass = current_modelconfig['model']['num_classes']     
        self.dim_in = current_modelconfig['model'].get('dim_in')
        self.input_dim = None
        # Pretrained networks (e.g. easymode) record the tomogram voxel size they expect.
        self.model_voxel_size = current_modelconfig['model'].get('voxel_size')

        # Print a message if Model Soup is Enabled
        if self.apply_modelsoup:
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


    def _run_slab_inference(self, input_data, voxel_size: float):
        """Label maps from an easymode slab network: foreground where its probability exceeds the
        model's threshold. TTA and tiling follow Ais (see octopi.pytorch.slab_inference)."""
        results = []
        for sample in input_data:
            try:
                prob = slab_inference.predict_slab_3d(
                    self.model, sample[0].cpu().numpy(), voxel_size, self.slab['apix'],
                    self.slab['model_depth'], self.slab['z_jitter'],
                    ntta=self.ntta, batch_size=self.sw_bs,
                )
            except torch.cuda.OutOfMemoryError as e:
                # The CPU-assembly fallback would not help: only the tiles live on the GPU.
                raise RuntimeError(
                    f"The GPU ran out of memory running {self.sw_bs} easymode tiles at a time; "
                    "lower --sliding-window-batch-size."
                ) from e
            results.append(torch.from_numpy((prob > self.slab['threshold']).astype(np.uint8)))
        return results

    def _run_inference(self, input_data, voxel_size: Optional[float] = None):
        """
        Main inference function that handles all combinations - Model Soup and/or TTA
        Now does LOGIT-LEVEL averaging across TTA and models, then softmax once.
        voxel_size (Å/px of input_data) is only used, and required, by easymode slab networks.
        """
        if self.slab:
            return self._run_slab_inference(input_data, voxel_size)

        if self.sw is not None:
            self.sw_bs = self.sw

        batch_size = input_data.shape[0]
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

    def predict(self, input_data, voxel_size: Optional[float] = None):
        """Run Prediction from an Input Tomogram.
        Args:
            input_data (torch.Tensor or np.ndarray): Input tomogram of shape [Z, Y, X]
            voxel_size (float, optional): Its voxel size in Å. Required for easymode slab networks.
        Returns:
            Predicted segmentation mask of shape [Z, Y, X]
        """
        if self.slab and voxel_size is None:
            raise ValueError("easymode slab networks need the tomogram's voxel_size.")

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
        if not self.slab:   # slab networks move only their tiles to the GPU
            input_data = input_data.to(self.device)

        try:
            pred = self._run_inference(input_data, voxel_size)[0]
        except BaseException as e:
            if not self._is_cuda_oom(e):
                raise
            print('[WARNING] CUDA out of memory. Falling back to CPU assembly/averaging.')
            self._clear_cuda()
            self._set_cpu_assembly_mode(True)  
            pred = self._run_inference(input_data, voxel_size)[0]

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

        mvs = self.model_voxel_size
        if mvs and abs(float(voxel_spacing) - float(mvs)) > 0.05 * float(mvs):
            self._print(
                f"[WARNING] This model expects tomograms at {mvs} Å/px but they are at "
                f"{voxel_spacing} Å/px. Results are usually much better at the training voxel size "
                f"(e.g. --tomo-uri <algorithm>@{mvs})."
            )

        # Create Dataloader for the Copick Config and RunIDs
        self.test_loader, self.test_dataset = dataio.create_predict_dataloader(
            self.config, voxel_spacing, tomo_algorithm, runIDs, num_tomos_per_batch
        )

        # Save the inference parameters
        seg_info = [name, userid, sessionid]
        if self.rank == 0: self.save_parameters(tomo_algorithm, voxel_spacing, seg_info)

        # Determine Input Crop Size.
        if self.input_dim is None and not self.slab:
            self.input_dim = dataio.get_input_dimensions(self.test_dataset, self.dim_in)
        
        # Main Loop for Inference
        for data in tqdm(self.test_loader, desc=f"Segmenting Tomograms on GPU: {self.device}"):
            
            # Run inference on the tomogram (slab networks move only their tiles to the GPU)
            tomogram = data['image'] if self.slab else data['image'].to(self.device)
            try:
                preds = self._run_inference(tomogram, voxel_spacing)
            except BaseException as e:
                # If the error is not a CUDA out-of-memory error, re-raise it
                if not self._is_cuda_oom(e):
                    raise e
                print('[WARNING] CUDA out of memory. Falling back to CPU.')
                self._clear_cuda()
                self._set_cpu_assembly_mode(True) 
                preds = self._run_inference(tomogram, voxel_spacing)
            
            # Write the Prediction to the corresponding runs
            for i in range(len(preds)):
                pred = preds[i].cpu().numpy()
                run = self.root.get_run(data['runid'][i])
                writers.segmentation(
                    run, pred,
                    userid, name, sessionid,
                    voxel_spacing
                )

        # Print completion message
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
            'labels': model_config['labels'],
            'model': {
                'configs': self.model_config,
                'weights': self.model_weights
            },
            'parameters': (
                {'tile_bs': self.sw_bs, 'ntta': self.ntta, 'threshold': self.slab['threshold']}
                if self.slab else
                {'sw_bs': self.sw_bs, 'overlap': self.overlap, 'ntta': self.ntta}
            ),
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