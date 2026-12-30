# OCTOPI 🐙🐙🐙

[![License](https://img.shields.io/pypi/l/octopi.svg?color=green)](https://github.com/Biohub/octopi/raw/main/LICENSE)
[![PyPI](https://img.shields.io/pypi/v/octopi.svg?color=green)](https://pypi.org/project/octopi)
[![Python Version](https://img.shields.io/pypi/pyversions/octopi.svg?color=green)](https://www.python.org/)
[![Preprint](https://img.shields.io/badge/preprint-Research%20Square-blue)](https://www.researchsquare.com/article/rs-10374846/v1)

**O**bject dete**CT**ion **O**f **P**rote**I**ns. A deep learning framework for Cryo-ET 3D particle picking with autonomous model exploration capabilities.

## 🚀 Introduction

octopi addresses a critical bottleneck in cryo-electron tomography (cryo-ET) research: the efficient identification and extraction of proteins within complex cellular environments. As advances in cryo-ET enable the collection of thousands of tomograms, the need for automated, accurate particle picking has become increasingly urgent.

Our deep learning-based pipeline streamlines the training and execution of 3D autoencoder models specifically designed for cryo-ET particle picking. Built on [copick](https://github.com/copick/copick), a storage-agnostic API, octopi seamlessly accesses tomograms and segmentations across local and remote environments. 

## 🧩 Core Features

- **3D U-Net Training**: Train and evaluate custom 3D U-Net models for particle segmentation
- **Automatic Architecture Search**: Explore optimal model configurations using Bayesian optimization via Optuna
- **Flexible Data Access**: Seamlessly work with tomograms from local storage or remote data portals
- **HPC Ready**: Built-in support for SLURM-based clusters
- **Experiment Tracking**: Integrated MLflow support for monitoring training and optimization
- **Dual Interface**: Use via command-line or Python API
- **Agentic Support**: Drive the full workflow from Claude Code, Codex, and other AI coding agents with the bundled skill and MCP server

## 🚀 Quick Start

### Installation

Octopi is available on PyPI and can be installed using pip:
```bash
pip install octopi
```

### Basic Usage

A particle picking run is a sequence of `octopi` subcommands on a [copick](https://github.com/copick/copick) project:

| Step | Command | What it does |
|------|---------|--------------|
| 1 | `octopi create-targets` | Turn picks or segmentations into training targets |
| 2 | `octopi train` or `octopi model-explore` | Train one model, or search for the best architecture |
| 3 | `octopi segment` | Predict segmentation masks on tomograms |
| 4 | `octopi localize` | Convert the masks into particle coordinates |
| 5 | `octopi evaluate` | Score the coordinates against ground truth |

The [quick start](https://biohub.github.io/octopi/getting-started/quickstart/) walks through each step with example commands.

You can also let an AI coding agent build and run these commands for you. octopi ships a skill and MCP server for Claude Code, Codex, and other agents; see the [agent guide](https://biohub.github.io/octopi/user-guide/claude-code-mcp/) for setup.

## 📚 Documentation

For detailed documentation, tutorials, CLI and API reference, visit our [documentation](https://biohub.github.io/octopi/).

## 📄 Citation

If you use octopi in your research, please use the following BibTeX entry.

```bibtex
@article{schwartz2026octopi,
  title     = {Automated in situ CryoET Structure Determination with a Self-Configuring Workflow},
  author    = {Schwartz, Jonathan and Ji, Daniel and Ermel, Utz and Hutchings, Joshua and Woldeyes, Rahel and Zhao, Zhuowen and Henkel, Christof an d Ali, Mallak and Yu, Yue and Agard, David and Paraan, Mohammadreza and Carragher, Bridget and Kimanius, Dari},
  note      = {Preprint},
  year      = {2026},
  doi       = {10.21203/rs.3.rs-10374846/v1}
}
```

## 🤝 Contributing

## Code of Conduct

This project adheres to the Contributor Covenant [code of conduct](https://github.com/chanzuckerberg/.github/blob/master/CODE_OF_CONDUCT.md).
By participating, you are expected to uphold this code. 
Please report unacceptable behavior to [opensource@chanzuckerberg.com](mailto:opensource@chanzuckerberg.com).

## 🔒 Security

If you believe you have found a security issue, please responsibly disclose by contacting us at security@chanzuckerberg.com.


