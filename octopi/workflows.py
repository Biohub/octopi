from octopi.extract.localize import process_localization
from octopi.extract.helpers import resolve_device
import octopi.processing.evaluate as octopi_evaluate
from monai.metrics import ConfusionMatrixMetric
from octopi.models import common as builder
from octopi.models.common import wrap_loss_for_ds
from octopi.engine import inference
from octopi.engine import trainer
from octopi.utils import io, parsers
import multiprocess as mp
from pprint import pprint
import copick, torch, os
from tqdm import tqdm
    
def train(data_generator, loss_function, batch_size = 16,
          model_config = None, model_weights = None, lr0 = 1e-3,
          model_save_path = 'results', best_metric = 'fBeta2',
          num_epochs = 1000, use_ema = True, val_interval = 10,
          sw_bs = 4, overlap = 0.5, class_weights = None):
    """
    Train a UNet Model for Segmentation

    Args:
        config (str): Path to the Copick Config File
        target_info (list): List containing the target user ID, target session ID, and target algorithm
        tomo_algorithm (str): The tomographic algorithm to use for segmentation
        voxel_size (float): The voxel size of the data
        loss_function (str): The loss function to use for training
        model_config (dict): The model configuration
        model_weights (str): The path to the model weights
        trainRunIDs (list): The list of run IDs to use for training
        validateRunIDs (list): The list of run IDs to use for validation
        model_save_path (str): The path to save the model
        best_metric (str): The metric to use for early stopping
        num_epochs (int): The number of epochs to train for
        val_interval (int): The number of epoch intervals for validation during training
        sw_bs (int): The sliding window batch size for validation
        overlap (float): The overlap for sliding window inference during validation
    """

    # extract the model config from full config dict
    if isinstance(model_config, dict) and 'model' in model_config: 
        model_config = model_config['model']
    elif model_config is None: 
        print('No Model Configuration Provided, Using Default Configuration')
        model_config = builder.get_default_unet_params()
        model_config['num_classes'] = data_generator.Nclasses
        print(model_config)

    # Monai Functions
    metrics_function = ConfusionMatrixMetric(include_background=False, metric_name=["recall",'precision','f1 score'], reduction="none")

    # Build the Model
    model_builder = builder.get_model(model_config['architecture'])
    model = model_builder.build_model(model_config)

    # Wrap loss with DeepSupervisionLoss if the model uses deep supervision
    loss_function = wrap_loss_for_ds(loss_function, model_config)

    # Load the Model Weights if Provided
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if model_weights:
        print(f'Loading Model Weights from: {model_weights}\n')
        state_dict = torch.load(model_weights, map_location=device, weights_only=True)
        model.load_state_dict(state_dict)
    model.to(device)

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr0, weight_decay=1e-3
    )

    # Create UNet-Trainer
    model_trainer = trainer.ModelTrainer(
        model, device, loss_function, metrics_function,
        optimizer, use_ema = use_ema
    )
    model_trainer.sw_bs = sw_bs
    model_trainer.overlap = overlap
    model_trainer.class_weights_dict = class_weights

    # Pretty Print all the Training Parameters
    print('🔍 Training Parameters:')
    parameters = {
        'labels': io.check_target_config_path(data_generator)['input']['labels'],
        'dataloader': data_generator.get_dataloader_parameters()
    }
    pprint(parameters, indent=2)
    print()

    # Train the Model
    print(f'🔃 Starting Training...\nSaving Results to: {model_save_path}/\n')
    cfg_name = os.path.join(model_save_path, "model_config.yaml")
    io.save_init_model_config(model_builder, data_generator, cfg_name)
    results = model_trainer.train(
        data_generator, model_save_path, max_epochs=num_epochs,
        crop_size=model_config['dim_in'], my_num_samples=batch_size,
        val_interval=val_interval, best_metric=best_metric, verbose=True
    )
    print('✅ Training Complete!')

    # Save parameters and results
    print(f'💾 Saving Training Results...\n')
    io.save_parameters_to_yaml(model_builder, model_trainer, data_generator, cfg_name)
    io.save_results_to_csv(results, os.path.join(model_save_path, "results.csv"))

def segment(config, model_weights, model_config = None,
            tomo_uri = 'wbp@10.0', seg_uri = 'predict:octopi/1',
            run_ids = None, batch_size = 1, swbs = 4, overlap = 0.5, ntta = None):
    """
    Segment a Dataset using a Trained Model or Ensemble of Models

    Args:
        config (str): Path to the Copick Config File
        model_weights (str, list): The path to the model weights, a pretrained checkpoint alias
            (e.g. "tomogram-boundary" or "easymode:ribosome"), or a list of these. Models with
            identical labels are averaged (model soup); models with different labels are each run
            and merged into one multi-label segmentation (labels numbered 1, 2, ... in list order;
            where models overlap, the one listed first wins)
        model_config (str, list): The model configuration or a list of model configurations. May be omitted when model_weights is a checkpoint alias
        tomo_uri (str): Tomogram URI in the form "algorithm@voxel_size", e.g. "wbp@10.0"
        seg_uri (str): Segmentation output URI in the form "name:user_id/session_id", e.g. "predict:octopi/1"
        swbs (int): The sliding window batch size for inference
        overlap (float): The overlap between sliding windows for inference
        ntta (int): The number of test-time augmentations for inference. None (default) uses each
            model's own default: 4 for octopi models, 2 for easymode networks (easymode's default)
        run_ids (list): The list of run IDs to use for segmentation
    """

    # Parse the Tomogram URI
    if '@' not in tomo_uri:
        raise ValueError(f"Tomogram URI '{tomo_uri}' must contain '@' for voxel size, e.g. 'wbp@10.0'.")
    tomo_algorithm, voxel_size = tomo_uri.split('@')
    voxel_size = float(voxel_size)

    # Parse the Segmentation URI
    seg_name, seg_userid, seg_sessionid = parsers.parse_target(seg_uri)
    seg_userid = seg_userid or 'octopi'
    seg_sessionid = seg_sessionid or '1'

    # Initialize the Predictor
    gpu_count = torch.cuda.device_count()
    if gpu_count > 1:
        print(f"# of GPUs Available: {gpu_count} -- Using Multi-GPU Predictor.")
        predict = inference.MultiGpuPredictor(
            config, model_config, model_weights,
            sw_bs=swbs, overlap=overlap, ntta=ntta
        )
    else:
        print(f"# of GPUs Available: {gpu_count} -- Using Single-GPU Predictor.")
        predict = inference.Predictor(
            config, model_config, model_weights,
            sw_bs=swbs, overlap=overlap, ntta=ntta
        )

    # Run batch prediction and Save Processing Parameters
    predict.batch_predict(
        runIDs=run_ids,
        num_tomos_per_batch=batch_size,
        tomo_algorithm=tomo_algorithm,
        voxel_spacing=voxel_size,
        name=seg_name,
        userid=seg_userid,
        sessionid=seg_sessionid
    )

# build once inside each pool worker so the copick root is
# never pickled/sent across processes (pickling a portal-backed root 
# recurses through its gql schema and raises RecursionError).
_LOCALIZE_CTX = {}


def _localize_init(config, objects, seg_info, method, voxel_size, filter_size,
                   radius_min_scale, radius_max_scale, pick_session_id, pick_user_id, device):
    import copick
    _LOCALIZE_CTX['root'] = copick.from_file(config)
    _LOCALIZE_CTX['args'] = (objects, seg_info, method, voxel_size, filter_size,
                             radius_min_scale, radius_max_scale, pick_session_id, pick_user_id, device)


def _localize_worker(run_id):
    root = _LOCALIZE_CTX['root']
    args = _LOCALIZE_CTX['args']
    return process_localization(root.get_run(run_id), *args)


def localize(config, voxel_size, seg_info, pick_user_id, pick_session_id, n_procs = 16,
            method = 'watershed', filter_size = 10, radius_min_scale = 0.4, radius_max_scale = 1.0,
            run_ids = None, pick_objects = None, seg_label = None, device = 'auto'):
    """
    Extract 3D Coordinates from the Segmentation Maps

    Args:
        config (str): Path to the Copick Config File
        voxel_size (float): The voxel size of the data
        seg_info (list): The segmentation information
        pick_user_id (str): The user ID of the pick
        pick_session_id (str): The session ID of the pick
        n_procs (int): The number of processes to use for parallelization
        method (str): The method to use for localization
        filter_size (int): The filter size to use for localization
        radius_min_scale (float): The minimum radius scale to use for localization
        radius_max_scale (float): The maximum radius scale to use for localization
        run_ids (list): The list of run IDs to use for localization
        seg_label (int): Segmentation label value to extract for all objects. When set,
            overrides the copick/model config labels (use for binary masks, foreground=1).
        device (str): 'auto' (CUDA if available), 'cpu', 'cuda' or 'cuda:N'. The picks are the same
            on every device. All processes share one GPU; the 'com' method always runs on CPU.

    Returns:
        dict: The resolved ``device`` and, per object, how often each route was used
            and the distance-transform cap was reached (``objects``).
    """

    # Resolve once here so an unavailable device fails before any work starts
    device = resolve_device(device) if method == 'watershed' else 'cpu'
    summary = {'device': device, 'objects': {}}

    # Load the Copick Config
    root = copick.from_file(config)

    # Get objects that can be Picked build into mutable rows
    objects = [[obj.name, int(obj.label), float(obj.radius)]
            for obj in root.pickable_objects if obj.is_particle]

    # Verify each object has the required attributes
    for obj in objects:
        if len(obj) < 3 or not isinstance(obj[2], (float, int)):
            raise ValueError(f"Invalid object format: {obj}. Expected a tuple with (name, label, radius).")
  
    if seg_label is not None:
        for row in objects:
            row[1] = int(seg_label)
    else:
        # Load the Model Output Configuration
        seg_config = io.get_config(config, seg_info[0], 'segment', seg_info[1], seg_info[2])

        # sync labels from the model config and remove objects not in model labels
        label_map = seg_config.get('labels', {})
        for row in objects.copy():  # avoid modifying the list while iterating
            name, label, radius = row
            if name in label_map and label != label_map[name]:
                row[1] = int(label_map[name])  # mutate in place
            elif name not in label_map: # remove this entry from objects
                objects.remove(row)

    # Filter objects based on the provided list
    if pick_objects is not None:
        objects0 = objects.copy()  # avoid modifying the list while iterating for error tracking
        objects = [obj for obj in objects if obj[0] in pick_objects]
        if len(objects) == 0:
            raise ValueError(f"No valid objects found for localization after filtering. Mismatched names: {pick_objects} and {[obj[0] for obj in objects0]}")

    # Print the objects that will be localized 
    print(f'Objects to be localized:\n{objects}\n')

    # Get all RunIDs
    if run_ids is None:
        run_ids = [run.name for run in root.runs]
    n_run_ids = len(run_ids)

    # Exit if No Runs are Available
    if n_run_ids == 0:
        print(f"No runs available for localization with the specified voxel size - {voxel_size}.\nExiting...")
        return summary

    # Run Localization - Main Parallelization Loop.
    # Rebuilds the copick root in _localize_init to prevent pickling issues.
    print(f"Using {n_procs} processes to parallelize across {n_run_ids} run IDs (device: {device}).")
    ctx = mp.get_context("spawn")
    initargs = (config, objects, seg_info, method, voxel_size, filter_size,
                radius_min_scale, radius_max_scale, pick_session_id, pick_user_id, device)
    with ctx.Pool(processes=n_procs, initializer=_localize_init, initargs=initargs) as pool:
        with tqdm(total=n_run_ids, desc="Localization", unit="run") as pbar:
            for run_counters in pool.imap_unordered(_localize_worker, run_ids, chunksize=1):
                for name, counters in run_counters.items():
                    total = summary['objects'].setdefault(name, {})
                    for key, value in counters.items():
                        total[key] = total.get(key, 0) + value
                pbar.update(1)

    print('✅ Localization Complete!')
    return summary
    

def evaluate(config, 
             gt_user_id, gt_session_id,
             pred_user_id, pred_session_id,
             run_ids = None, distance_threshold = 0.5, save_path = None):
    """
    Evaluate the Localization on a Dataset

    Args:
        config (str): Path to the Copick Config File
        gt_user_id (str): The user ID of the ground truth
        gt_session_id (str): The session ID of the ground truth
        pred_user_id (str): The user ID of the predicted coordinates
        pred_session_id (str): The session ID of the predicted coordinates
        run_ids (list): The list of run IDs to use for evaluation
        distance_threshold (float): The distance threshold to use for evaluation
        save_path (str): The path to save the evaluation results
    """
             
    print('Running Evaluation on the Following Query:')
    print(f'Distance Threshold: {distance_threshold}')
    print(f'GT User ID: {gt_user_id}, GT Session ID: {gt_session_id}')
    print(f'Pred User ID: {pred_user_id}, Pred Session ID: {pred_session_id}')
    print(f'Run IDs: {run_ids}')
    
    # Load the Copick Config
    root = copick.from_file(config) 

    # For Now Lets Assume Object Names are None..
    object_names = None

    # Run Evaluation
    eval = octopi_evaluate.evaluator(
        config,
        gt_user_id,
        gt_session_id,
        pred_user_id,
        pred_session_id, 
        object_names=object_names
    )

    eval.run(
        distance_threshold_scale=distance_threshold, 
        runIDs=run_ids, save_path=save_path
    )

