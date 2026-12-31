import rich_click as click

# Configure rich-click
click.rich_click.USE_RICH_MARKUP = True
click.rich_click.SHOW_ARGUMENTS = True
click.rich_click.GROUP_ARGUMENTS_OPTIONS = True

click.rich_click.COMMAND_GROUPS = {
    "routines": [
        {
            "name": "Pre-Processing",
            "commands": ["download", "import", "create-targets"]
        },
        {
            "name": "Training",
            "commands": ["train", "model-explore"]
        },
        {
            "name": "Inference",
            "commands": ["segment", "localize", "evaluate", "extract"]
        },
        {
            "name": "AI Agents",
            "commands": ["agents"]
        }
    ]
}

# Define option groups for all subcommands
# Key format: "parent_command_name subcommand_name" or just "subcommand_name"
click.rich_click.OPTION_GROUPS = {
    "routines train": [
        {
            "name": "Input/Output Arguments",
            "options": ["--config", "--tomo-uri", "--target-uri",
                       "--trainRunIDs", "--validateRunIDs", "--data-split", "--output"]
        },
        {
            "name": "Fine-Tuning Arguments",
            "options": ["--model-config", "--model-weights"]
        },
        {
            "name": "Training Arguments",
            "options": ["--num-epochs", "--val-interval", "--ncache-tomos", "--best-metric", 
                       "--batch-size", "--lr", "--tversky-alpha", "--background-ratio"]
        },
        {
            "name": "UNet-Model Arguments",
            "options": ["--Nclass", "--channels", "--strides", "--res-units", "--dim-in"]
        }        
    ],
    "routines create-targets": [
        {
            "name": "Input Arguments",
            "options": ["--config", "--target", "--picks-session-id", "--picks-user-id",
                       "--run-ids"]
        },
        {
            "name": "Parameters",
            "options": ["--tomo-uri", "--radius-scale"]
        },
        {
            "name": "Output Arguments",
            "options": ["--target-uri"]
        }
    ],
    "routines segment": [
        {
            "name": "Input Arguments",
            "options": ["--config", "--tomo-uri", "--run-ids"]
        },
        {
            "name": "Model Arguments",
            "options": ["--model-config", "--model-weights"]
        },
        {
            "name": "Inference Arguments",
            "options": ["--seg-uri", "--sliding-window-batch-size", "--overlap", "--ntta"]
        }
    ],
    "routines localize": [
        {
            "name": "Input Arguments",
            "options": ["--config", "--method", "--seg-uri", "--voxel-size", "--runIDs"]
        },
        {
            "name": "Localize Arguments",
            "options": ["--radius-min-scale", "--radius-max-scale", "--filter-size", 
                       "--pick-objects", "--n-procs", "--device"]
        },
        {
            "name": "Output Arguments",
            "options": ["--pick-session-id", "--pick-user-id"]
        }
    ],
    "routines model-explore": [
        {
            "name": "Input/Output Arguments",
            "options": ["--config", "--tomo-uri", "--target-uri",
                       "--trainRunIDs", "--validateRunIDs", "--data-split", "--output",  "--study-name",]
        },
        {
            "name": "Training Arguments",
            "options": ["--model-type", "--num-epochs", "--val-interval", 
                       "--ncache-tomos", "--best-metric", "--background-ratio",
                       "--num-trials", "--random-seed"]
        },
        {
            "name": "Submitit Arguments",
            "options": ["--submitit", "--njobs", "--cpu-constraint", "--gpu-constraint", "--timeout"]
        }
    ],
    "routines evaluate": [
        {
            "name": "Input Arguments",
            "options": ["--config", "--ground-truth-user-id", "--ground-truth-session-id",
                       "--predict-user-id", "--predict-session-id", "--run-ids"]
        },
        {
            "name": "Evaluation Parameters",
            "options": ["--distance-threshold-scale", "--object-names"]
        },
        {
            "name": "Output Arguments",
            "options": ["--save-path"]
        }
    ],
    "routines extract mb-picks": [
        {
            "name": "Input Arguments",
            "options": ["--config", "--voxel-size", "--picks-uri",
                        "--seg-uri", "--runIDs"]
        },
        {
            "name": "Parameters",
            "options": ["--threshold", "--n-procs"]
        },
        {
            "name": "Output Arguments",
            "options": ["--save-user-id", "--save-session-id"]
        }
    ],
    "routines extract seg": [
        {
            "name": "Input Arguments",
            "options": ["--config", "--name", "--seg-uri", "--run-ids"]
        },
        {
            "name": "Output Arguments",
            "options": ["--user-id", "--session-id"]
        }
    ],
    "routines download": [
        {
            "name": "Input Arguments",
            "options": ["--config", "--datasetID", "--overlay-path"]
        },
        {
            "name": "Tomogram Settings",
            "options": ["--dataportal-name", "--target-tomo-type"]
        },
        {
            "name": "Voxel Settings",
            "options": ["--input-voxel-size", "--output-voxel-size"]
        }
    ],
    "routines agents install": [
        {
            "name": "Scope",
            "options": ["--target", "--agent", "--project-path"]
        },
        {
            "name": "MCP Server",
            "options": ["--mcp", "--desktop", "--python-path"]
        },
        {
            "name": "Options",
            "options": ["--force", "--help"]
        }
    ],
    "routines agents status": [
        {
            "name": "Scope",
            "options": ["--target", "--agent", "--project-path"]
        }
    ],
    "routines agents uninstall": [
        {
            "name": "Scope",
            "options": ["--target", "--agent", "--project-path"]
        },
        {
            "name": "MCP Server",
            "options": ["--desktop"]
        },
        {
            "name": "Options",
            "options": ["--force", "--help"]
        }
    ],
}