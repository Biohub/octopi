# Inference Guide

This guide covers how to apply your trained Octopi models to generate predictions and extract particle coordinates from new tomograms. Inference is a two-step process: segmentation followed by localization.

## Overview 

Octopi inference follows a systematic two-step approach:

1. **Segmentation** - Apply trained model to generate 3D probability masks with test-time augmentation (TTA).
2. **Localization** - Convert probability masks into 3D coordinates using size-based filtering.
3. **Extraction (Optional)** - Isolate a single object from a prediction, or split picks by membrane proximity.
4. **Evaluation (Optional)** - Compare predicted coordinates against ground truth annotations.

??? tip "URI Formats"
    Octopi commands identify tomograms, segmentations, and picks with short URI strings instead of separate flags for each part.

    | Resource | Format | Example | Used by |
    |----------|--------|---------|---------|
    | **Tomogram** | `algorithm@voxel_size` | `wbp@10.0` | `--tomo-uri` — repeatable for multi-source training (`train`/`model-explore` only): mix voxel sizes and/or reconstruction algorithms, e.g. `--tomo-uri wbp@10.0 --tomo-uri denoised@10.0` |
    | **Segmentation** | `name:user_id/session_id` | `predict:octopi/1` | `--seg-uri` |
    | **Picks / targets** | `name:user_id/session_id` | `ribosome:manual/1` | `--picks-uri` |

    Everything after `name` is optional — `name`, `name:user_id`, and `name:user_id/session_id` are all valid, and the legacy comma form `name,user_id,session_id` still works.

    `octopi localize` is the one exception — since it *writes* new picks rather than reading an existing pick set, its output is specified with separate `--pick-user-id`/`--pick-session-id` flags instead of a combined URI.

??? tip "Parallelism and Resource Utilization"

    Octopi parallelizes inference workloads at the **run level**, automatically adapting to the available compute resources.

    !!! info "Segmentation (`octopi segment`)"
        - Uses **GPU-based parallelism**
        - On a system with **N GPUs**, up to **N runs** are segmented concurrently
        - Each worker processes one tomogram at a time using a single GPU
        - Parallelism scales from a single workstation to multi-GPU HPC nodes

    !!! info "Localization (`octopi localize`)"
        - Uses **CPU-based parallelism**: multiple tomograms are localized concurrently across available CPU cores
        - No GPU is required. If one is available, the `watershed` method uses every visible GPU automatically, and the CPU workers share them
        - The picks are the same with and without a GPU

    On shared HPC systems, the degree of parallelism is determined by the number of GPUs (for segmentation) or CPU cores (for localization) allocated to the job.

## Segmentation 

Generate segmentation prediction masks for tomograms using your trained model.

```bash
octopi segment \
    --config config.json \
    --model-config best_model_config.yaml \
    --model-weights best_model.pth \
    --tomo-uri wbp@10.0 \
    --seg-uri predict:unet/1
```

??? info "`octopi segment -h`"

    === "Input"

        | Parameter | Description | Default | Notes |
        |----------|-------------|---------|------|
        | `--config` | Path to the CoPick configuration file. | – | Required |
        | `--tomo-uri` | Tomogram URI in the form `alg@voxel_size`. Must match training. | `wbp@10.0` | Example: `denoised@10.0` |

    === "Model"

        | Parameter | Description | Notes |
        |----------|-------------|------|
        | `--model-config` | Model configuration file(s). | Required for local weights; comma-separated for ensembles. Omit when `--model-weights` is a Hugging Face checkpoint alias |
        | `--model-weights` | Model weight file(s), or a pretrained checkpoint alias. | Must match `--model-config` order for local files |

    === "Inference"

        | Parameter | Description | Default | Notes |
        |----------|-------------|---------|------|
        | `--seg-uri` | Output segmentation URI (`name:user_id/session_id`). | `predict:octopi/1` | Used to organize results |
        | `--sliding-window-batch-size` | Batch size for sliding-window inference. | `4` | |
        | `--overlap` | Overlap fraction between sliding windows. | `0.5` | |
        | `--ntta` | Number of test-time augmentation rotations. | `4` | Higher values improve accuracy at the cost of runtime |
        | `--run-ids` | Specific run IDs to segment. | All runs | Example: `run1,run2` |

### Model Ensembles

`octopi segment` supports **model ensembles** by providing multiple model configurations and weights as comma-separated lists.

```bash
octopi segment \
    --config config.json \
    --model-config model1.yaml,model2.yaml \
    --model-weights model1.pth,model2.pth \
    --seg-uri ensemble:octopi/1
```

### Pretrained Checkpoints

In development! Only one pre-trained model is available. More to come.

!!! tip "Skip training with a pretrained checkpoint"

    Pass a checkpoint name from the  Hugging Face Hub repo as `--model-weights`. It's downloaded and cached automatically, so `--model-config` can be omitted.

    ```bash
    octopi segment \
        --config config.json \
        --tomo-uri wbp@10.0 \
        --model-weights tomogram-boundary \
        --seg-uri predict:octopi/1
    ```

    💡 - See the [model card](https://huggingface.co/biohub/octopi) for the full list of available checkpoints.

### Pretrained easymode networks

octopi can run the pretrained networks from [easymode](https://github.com/mgflast/easymode)
(Mart G. F. Last) in PyTorch, without installing TensorFlow. Pass `easymode:<feature>` as
`--model-weights` (no `--model-config` needed):

```bash
octopi segment \
    --config config.json \
    --tomo-uri wbp@10.0 \
    --model-weights easymode:ribosome \
    --seg-uri ribosome:easymode/1
```

On first use the network is downloaded from the author's Hugging Face repo
([`mgflast/easymode-v2`](https://huggingface.co/mgflast/easymode-v2)), converted to PyTorch, and
cached (in `octopi/cache`, or `$OCTOPI_CACHE_DIR` if set); later runs reuse the converted copy and
update it when easymode publishes a new version.

Every feature in easymode's registry can be used, both its native 3D networks (`.h5`) and those
packaged for Ais (`.scnm`: 2.5D and 3D-slab networks). Write the feature with `-` or `_`
(`easymode:atp-synthase` or `easymode:atp_synthase`). At the time of writing these are:

| Kind | Features |
|---|---|
| Particles / filaments | `ribosome`, `atp-synthase`, `tric`, `proteasome`, `ferritin`, `vault`, `prohibitin`, `hfimpdh`, `npc`, `microtubule`, `actin`, `intermediate-filament`, `mip` |
| Membranes / organelles | `membrane`, `mitochondrion`, `nuclear-envelope`, `nucleus`, `lipid-droplet`, `cytoplasm`, `chromatin`, `cytoplasmic-granule`, `mitochondrial-granule`, `ice-particle`, `void` |

`easymode list` (or an unknown feature name, which prints the list) shows the current set.

- Pin a version with `easymode:<feature>/<version>`, e.g. `easymode:ribosome/sv3-3d`.
- The networks were trained on ~10 Å tomograms. Tomograms within ±3 Å of that (7–13 Å) are used
  as they are; octopi refuses tomograms further off. Some networks work at a coarser XY pixel size
  (e.g. 50 Å for `cytoplasm` and `mitochondrion`); octopi bins XY for them internally, as easymode
  does.
- octopi reproduces easymode's input normalization, tiling and test-time augmentation. By default
  it uses easymode's 2 test-time augmentations; `--ntta` changes that.
- Each network predicts one class, labelled with the feature name (`ribosome`, `atp-synthase`, ...).
  If the matching CoPick object has a different name, run `octopi localize` with
  `--label <value> --pick-objects <name>`.

#### Several features in one segmentation

List several networks to get one multi-label segmentation:

```bash
octopi segment \
    --config config.json \
    --tomo-uri wbp@10.0 \
    --model-weights easymode:membrane,easymode:mitochondrion,easymode:cytoplasm \
    --seg-uri organelles:easymode/1
```

- Labels are numbered `1, 2, ...` in the order the networks are listed (here membrane = 1,
  mitochondrion = 2, cytoplasm = 3). The mapping is printed and saved in the segment log
  (`<overlay>/logs/segment-<user>_<session>_<name>.yaml`, key `labels`), where `octopi localize`
  reads it.
- Where networks overlap, **the network listed first wins**: a voxel takes the label of the first
  network that predicts it above 0.5. Voxels that no network predicts above 0.5 are background.
  So list thin or small structures before the compartments that contain them: membranes before
  mitochondria and cytoplasm, particles before organelles. In the example above, membrane voxels
  stay membrane even where the mitochondrion network is also confident.
- A voxel gets only one label. If you need the full extent of each feature, including where
  features overlap, write particles and organelles to separate segmentations (two
  `octopi segment` runs with different `--seg-uri`).
- Networks run one after another on the same loaded tomogram, so GPU memory does not grow with
  their number. For easymode networks, `--sliding-window-batch-size` is an upper limit: octopi
  measures one window and runs as many at once as fit in free GPU memory. If a GPU still runs out
  of memory, it lowers the batch, then the window size, and continues (8 GB GPUs work, just
  more slowly).
- Models with *identical* labels (e.g. two versions of the same network, or octopi checkpoints
  trained on the same targets) are still averaged as a model soup; a soup can be one entry of a
  multi-label run. octopi models (with `--model-config`) can be combined with easymode networks as
  long as label names do not clash.

!!! warning "License"

    The easymode networks are licensed **GPL-3.0** by their author, separately from octopi (MIT).
    octopi does not bundle or redistribute them: they are downloaded from the author's repo and
    converted on your machine. If you share the converted weights, they remain GPL-3.0. Please
    [cite easymode](https://www.biorxiv.org/content/10.64898/2026.05.19.726344v1) if you use them.

---

## Localization 

Convert segmentation masks into 3D particle coordinates using peak detection.

```bash
octopi localize \
    --config config.json \
    --seg-uri predict:unet/1 \
    --pick-session-id 1 --pick-user-id octopi
```

The localization algorithm uses **particle size information** from your copick configuration to filter predictions. For each protein type, Octopi reads the expected particle radius from the copick config file. Predicted candidates smaller than `radius * radius_min_scale` or larger than `radius * radius_max_scale` are discarded as noise.

### GPU acceleration

With the `watershed` method, `octopi localize` runs the binary opening, distance transform and peak filter on a GPU when one is available, and the watershed itself on the CPU. No flag is needed, and the coordinates are identical to a CPU-only run.

- The device is detected automatically: a GPU is used if there is one, the CPU otherwise. To keep a run on the CPU of a GPU machine, hide the GPU with `CUDA_VISIBLE_DEVICES="" octopi localize ...`.
- With several GPUs, the `--n-procs` workers are spread evenly over all of them. `CUDA_VISIBLE_DEVICES=0,1` restricts a run to the listed GPUs.
- `--n-procs` is the number of CPU workers, with or without a GPU. The watershed still runs on the CPU, so allocate one CPU core per worker alongside the GPUs. A GPU keeps up with about 16 workers; to go faster than that, add GPUs together with workers.
- The workers take turns on a GPU, so its memory use does not depend on how many of them are computing. Each one only keeps its CUDA context and its label volume there (together 0.4 to 0.7 GB for 73 million voxels). If the free memory cannot host all of them, fewer workers are started and a message says so.
- A volume that needs more memory than is free is processed in overlapping slabs, with the same result. A step that still does not fit, or runs out of memory because another program took it, falls back to the CPU.
- The GPUs, the workers on each, and the number of slabbed steps and CPU fallbacks are recorded under `execution` in the `localize-<user>_<session>.yaml` log.
- The `com` method always runs on the CPU.

Time for 121 tomograms of 184 x 630 x 630 voxels with six particle classes:

| GPUs | `--n-procs` | Time |
|---|---|---|
| none | 8 | 654 s |
| 1 L40S | 8 | 109 s |
| 1 L40S | 16 | 86 s |
| 2 L40S | 16 | 70 s |

**Large datasets.** One GPU is enough for tens of tomograms. For hundreds or more, request several GPUs and about 16 CPU cores per GPU, and set `--n-procs` to the number of cores: the workers are spread over all GPUs of the job. On a SLURM cluster, submit `octopi localize` in a batch script, or run it in an interactive GPU session:

```bash
#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gpus=2
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=1:00:00

octopi localize \
    --config config.json --seg-uri predict:unet/1 \
    --pick-user-id octopi --pick-session-id 1 --n-procs 32
```

??? info "`octopi localize -h`"

    === "Input"

        | Parameter | Description | Default | Notes |
        |----------|-------------|---------|------|
        | `--config` | Path to the CoPick configuration file. | – | Required |
        | `--method` | Localization algorithm to use. | `watershed` | Options: `watershed`, `com` |
        | `--seg-uri` | Segmentation input URI (`name:user_id/session_id`). | `predict:octopi/1` | Must match segmentation output |
        | `--voxel-size` | Voxel size (Å) for localization. | `10` | Must match segmentation |
        | `--runIDs` | Specific run IDs to localize. | All runs | Example: `run1,run2` |

    === "Localization"

        | Parameter | Description | Default | Notes |
        |----------|-------------|---------|------|
        | `--radius-min-scale` | Minimum particle radius scale factor. | `0.5` | Relative to config radius |
        | `--radius-max-scale` | Maximum particle radius scale factor. | `1.0` | Relative to config radius |
        | `--filter-size` | Filter size for peak detection (watershed). | `10` | Ignored for `com` |
        | `--pick-objects` | Specific objects to localize. | All objects | Example: `ribosome,apoferritin` |
        | `--n-procs` | Number of CPU processes for parallelization. | `8` | Shared between the visible GPUs, if any |

    === "Output"

        | Parameter | Description | Default | Notes |
        |----------|-------------|---------|------|
        | `--pick-session-id` | Session ID for particle picks. | `1` | Used for result grouping |
        | `--pick-user-id` | User ID for particle picks. | `octopi` | Used for result grouping |

## Extraction (Optional)

`octopi extract` is a command group for post-processing outputs you've already generated — isolating a single object from a raw multi-class prediction, or splitting picks by proximity to a membrane/organelle segmentation.

### Isolate a Single Object

Pull one object's mask out of a raw multi-class `octopi segment` prediction and save it as its own standalone segmentation.

```bash
octopi extract seg \
    --config config.json \
    --seg-uri predict:octopi/1 \
    --name membranes \
    --session-id 1
```

Octopi reads the inference log written by `octopi segment` to recover the voxel size and the object's integer label within the raw prediction, then writes a binary mask for just that object as a new segmentation.

??? info "`octopi extract seg -h`"

    === "Input"

        | Parameter | Description | Default | Notes |
        |----------|-------------|---------|------|
        | `--config` | Path to the CoPick configuration file. | – | Required |
        | `--name` | Object name to extract from the raw multi-class prediction. | – | Required. Example: `membranes` |
        | `--seg-uri` | Source segmentation to extract from (`name:user_id/session_id`). | `predict:octopi/1` | Must be a prediction written by `octopi segment` |
        | `--run-ids` | Specific run IDs to process. | All runs | Example: `run1,run2` |

    === "Output"

        | Parameter | Description | Default | Notes |
        |----------|-------------|---------|------|
        | `--user-id` | User ID for the extracted segmentation. | Source segmentation's user ID | |
        | `--session-id` | Session ID for the extracted segmentation. | `1` | |

### Membrane-Proximity Picks

This step splits an existing set of particle picks into two groups:

- **Membrane-close picks**: particles within a configurable distance threshold of a membrane/organelle segmentation.
- **Membrane-far picks**: particles outside that threshold.

```bash
octopi extract mb-picks \
    --config config.json \
    --picks-uri ribosome:octopi/1 \
    --seg-uri membrane:membrain-seg/1 \
    --save-user-id octopi \
    --save-session-id 10
```

For membrane-close particles, we can also **align orientations** so that each particle’s rotation is consistent with the local membrane normal (estimated from the vector between the particle and the closest organelle center).

??? tip "What this is useful for"
    - Separate membrane-associated particles from cytosolic/other particles for downstream analysis.
    - Generate a membrane-consistent orientation initialization for subtomogram averaging.
    - Keep the original picks intact while writing new split picks into new `user_id` / `session_id` slots.

=== "Inputs"

    This workflow requires two existing data products inside the same CoPick `run`:

    1. **Picks** (`picks_info = (object_name, user_id, session_id)`): 
        * the particle coordinates (and optionally orientations) you want to split.
    2. **Segmentation** (`seg_info = (seg_name, user_id, session_id)`): 
        * a membrane/organelle segmentation used to compute proximity.

    You also provide:

    - `distance_threshold` (in **voxels**, since distances are computed in the segmentation grid before scaling)
    - `voxel_size` (Å) for writing coordinates back in physical units

    **How proximity is computed**

    For each pick coordinate, we compute the closest voxel in the segmentation mask and measure the Euclidean distance.
    A pick is considered **membrane-close** if:

    `min_distance <= distance_to_seg <= distance_threshold`

    All other points are considered **membrane-far**.

=== "Output"

    The function writes **two new pick sets** back into the CoPick project:

    - **Close →** `(save_user_id, save_session_id)`
    - **Far →** `(save_user_id, save_session_id + 1)`

    !!! example "Example Output"

        1. **Membrane-close picks** are written to:
            - `object_name = picks_info[0]`
            - `user_id = save_user_id`
            - `session_id = save_session_id`

        2. **Membrane-far picks** are written to a *new* session ID:
            - `object_name = picks_info[0]`
            - `user_id = save_user_id`
            - `session_id = int(save_session_id) + 1`

        If your original picks were:
        - `(ribosome, data-portal, 0)`

        and you run extraction with:
        - `save_user_id = octopi`
        - `save_session_id = 10`

        then outputs will be:

        - membrane-close ribosomes → `(ribosome, octopi, 10)`
        - membrane-far ribosomes   → `(ribosome, octopi, 11)`

    ??? question "How are orienations handled?"

        - The routine reads the original pick orientations (4×4 transforms).
        - If **all rotations are identity**, it assumes the picks are unaligned and will compute an orientation for **membrane-close** points.

    ??? warning "Existing picks may be overwritten"
        If picks already exist at `(object_name, save_user_id, save_session_id)` or `(object_name, save_user_id, save_session_id+1)`,
        the routine will load them and overwrite their contents via `from_numpy(...)`.
        Use a fresh `save_session_id` if you want to preserve previous outputs.        

---

## Evaluation

Evaluate the particle coordinates against the coordinates that were used to generate the segmentation masks. 

```bash
octopi evaluate \
    --config config.json \
    --ground-truth-user-id data-portal --ground-truth-session-id 0 \
    --predict-user-id octopi --predict-session-id 1 \
    --output evaluate_results
```

??? tip "Setting class weights for evaluation (e.g. ML Challenge dataset)"

    Octopi reads per-class weights from the `metadata` field of each `pickable_object` in your CoPick config. Classes with `weight: 0` are excluded from the aggregate score entirely.

    ```json
    {
        "name": "ribosome",
        "is_particle": true,
        "label": 4,
        "radius": 150,
        "metadata": { "weight": 1 }
    }
    ```

    If `metadata` or `weight` is absent, the class defaults to a weight of `1`. See the [Class Weighting](training.md#class-weighting) section in the training guide for a full example.

??? abstract "Evaluation Metrics"

    - **Precision**: Fraction of predicted particles that are correct (TP / (TP + FP))
    - **Recall**: Fraction of true particles that were detected (TP / (TP + FN))  
    - **F1-Score**: Harmonic mean of precision and recall
    - **F-beta Score**: Weighted harmonic mean emphasizing recall (configurable β parameter)
    - **True Positives (TP)**: Correctly detected particles within distance threshold
    - **False Positives (FP)**: Predicted particles with no nearby ground truth
    - **False Negatives (FN)**: Ground truth particles with no nearby predictions

---

## Next Steps

You now have a complete workflow for applying Octopi models to new tomographic data. The inference pipeline transforms your trained models into actionable scientific results through robust segmentation, intelligent localization, and comprehensive evaluation.

For users who want to integrate Octopi into custom analysis pipelines or automate large-scale processing workflows, refer to the [API Tutorial](../api/index.md) to learn how to script new workflows programmatically with OCTOPI's Python interface.