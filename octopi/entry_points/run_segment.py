from octopi.entry_points import common
from typing import List, Optional
import rich_click as click

def inference(
    config: str,
    model_weights: str,
    model_config: str,
    tomo_uri: str,
    seg_uri: str,
    run_ids: List[str],
    swbs: int,
    overlap: float,
    ntta: Optional[int] = None
    ):
    """
    Perform segmentation inference using a model on provided tomograms.

    Args:
        config (str): Path to CoPick configuration file.
        run_ids (List[str]): List of tomogram run IDs for inference.
        model_weights (str): Path to the trained model weights file, or a pretrained checkpoint
            alias (e.g. "tomogram-boundary") to auto-download from the Hugging Face Hub.
        model_config (str): Path to the model configuration file.
        tomo_uri (str): Tomogram URI in the form "algorithm@voxel_size".
        seg_uri (str): Segmentation output URI in the form "name:user_id/session_id".
    """
    from octopi.workflows import segment

    if ',' in model_weights:
        model_weights = model_weights.split(',')
    if model_config and ',' in model_config:
        model_config = model_config.split(',')
    if isinstance(model_weights, list) and isinstance(model_config, list):
        if len(model_weights) != len(model_config):
            raise ValueError("Number of model weights and model configs must match for ensemble prediction.")
    if isinstance(model_weights, list):
        # Models with identical labels are averaged (soup); different targets are merged.
        print(f"\nUsing {len(model_weights)} models: {model_weights}")
        if model_config:
            print('Model Configs:', model_config)
    else:
        print("Using Single Model Segmentation.")


    segment(
        config, model_weights, model_config,
        tomo_uri=tomo_uri, seg_uri=seg_uri,
        run_ids=run_ids, swbs = swbs, overlap=overlap, ntta=ntta
    )

    print("✅ Inference completed successfully.")


@click.command('segment', no_args_is_help=True)
# Inference Arguments
@common.inference_parameters()
# Model Arguments
@common.inference_model_parameters()
# Input Arguments
@click.option(
    "-c", "--config", type=click.Path(exists=True), required=True,
    help="Path to copick configuration file" )
@click.option(
    "-uri", "--tomo-uri", type=str, required=False, default='wbp@10.0',
    help="Tomogram URI for Inference (tomo-alg@voxel-size)" 
)
def cli(config, tomo_uri,
        model_config, model_weights, seg_uri, run_ids,
        sliding_window_batch_size, overlap, ntta):
    """
    Segment volumes using trained neural network models.
    
    It supports single models, model ensembles (model soups: several models with the same labels,
    averaged) and multi-label segmentation (several models for different targets, merged into one
    segmentation; labels are numbered 1, 2, ... in the order given, and where models overlap the
    one listed first wins). Multi-GPU inference is
    automatically enabled when multiple GPUs are available.
    
    The segmentation masks are saved as zarr arrays in your copick project, organized by 
    segmentation name, user ID, and session ID for easy tracking and comparison.
    
    \b
    Examples:
      # Segment with a single model
      octopi segment -c config.json \\
        --tomo-uri wbp@10.0 \\
        --model-config model.yaml --model-weights model.pth \\
        --seg-uri predictions:octopi/1

    \b
      # Segment with a pretrained checkpoint from the Hugging Face Hub (auto-downloaded)
      octopi segment -c config.json \\
        --tomo-uri wbp@10.0 \\
        --model-weights tomogram-boundary \\
        --seg-uri predictions:octopi/1

    \b
      # Segment with a pretrained easymode network (GPL-3.0; downloaded and converted locally)
      octopi segment -c config.json \\
        --tomo-uri wbp@10.0 \\
        --model-weights easymode:ribosome \\
        --seg-uri ribosome:easymode/1

    \b
      # Several easymode networks merged into one multi-label segmentation
      # (ribosome = 1, atp-synthase = 2)
      octopi segment -c config.json \\
        --tomo-uri wbp@10.0 \\
        --model-weights easymode:ribosome,easymode:atp-synthase \\
        --seg-uri picking:easymode/1

    \b
      # Segment with model ensemble (comma-separated)
      octopi segment -c config.json \\
        --tomo-uri wbp@10.0 \\
        --model-config model1.yaml,model2.yaml \\
        --model-weights model1.pth,model2.pth \\
        --seg-uri ensemble:octopi/1
    
    \b
      # Segment specific runs only
      octopi segment -c config.json \\
        --tomo-uri wbp@10.0 \\
        --model-config model.yaml --model-weights model.pth \\
        --run-ids TS_001,TS_002,TS_003
    """
    
    # Call the inference function with parsed arguments; tomo_uri/seg_uri parsing
    # happens once, inside octopi.workflows.segment().
    print('\n🚀 Starting inference with Octopi...\n')
    inference(
        config=config,
        model_weights=model_weights,
        model_config=model_config,
        tomo_uri=tomo_uri,
        seg_uri=seg_uri,
        run_ids=run_ids,
        swbs=sliding_window_batch_size,
        overlap=overlap,
        ntta=ntta
    )

if __name__ == "__main__":
    cli()