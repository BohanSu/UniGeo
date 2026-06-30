<div align="center">

# UniGeo

### Reliability-Aware 3D Geometric Injection for Universal Person Re-identification

**ECCV 2026**

Bohan Su, Jiashuo Wang, Fangyi Liu, Mang Ye

[![Conference](https://img.shields.io/badge/ECCV-2026-1f6feb)](https://eccv.ecva.net/)
[![Task](https://img.shields.io/badge/Task-Universal%20Person%20Re--ID-0a7ea4)](https://github.com/BohanSu/UniGeo)
[![Status](https://img.shields.io/badge/Status-Code%20Release-2ea043)](https://github.com/BohanSu/UniGeo)
[![License: MIT](https://img.shields.io/badge/License-MIT-2ea043.svg)](LICENSE)

<img src="assets/unigeo_framework.png" width="95%" alt="UniGeo framework overview" />

</div>

This repository contains the official code release for **UniGeo**, a unified person re-identification framework that injects monocular 3D geometric priors through a reliability-aware gating mechanism. UniGeo is designed for heterogeneous deployment settings including standard holistic ReID, clothing-change ReID, occluded ReID, cross-modality ReID, UAV-based ReID, and aerial-ground transfer.

## Overview

Most universal or multi-scene ReID pipelines still rely primarily on appearance adaptation. UniGeo complements this line by treating monocular 3D geometry as **conditional structural evidence**: useful when appearance is ambiguous, but actively suppressed when 3D estimation is noisy or unnecessary.

### Key Ideas

- **Reliability-Aware Gate** learns when 3D structural cues should be injected or suppressed.
- **Decoupled SMPL modeling** separates global shape parameters and local joint topology.
- **Dual-stream residual fusion** preserves a strong 2D anchor while adding gated 3D compensation.
- **Unified multi-scene training** supports nine representative benchmarks and transfer protocols within one framework.

## Repository Scope

### Included

- core training and evaluation pipeline for the UniGeo dual-stream model
- public configs for the V12 dynamic line
- reproduction and rerun helper scripts
- lightweight notes for reproducibility and GitHub packaging

### Not Included

- datasets
- released checkpoints and cached features
- large archival logs and internal backup trees
- binary artifacts such as `.pth`, `.pt`, `.npy`, and `.npz`

## Repository Layout

```text
UniGeo/
|- assets/                     # README figures
|- configs/                    # Public training and reproduction configs
|- datasets/                   # Dataset loaders and joint dataloader builders
|- docs/                       # Reproduction and packaging notes
|- eval/                       # Evaluation-related modules
|- loss/                       # ReID loss functions
|- model/                      # Backbone and dual-stream model definitions
|- processor/                  # Training processors
|- scripts/                    # Reproduction and diagnostic helpers
|- solver/                     # Optimizer and scheduler utilities
|- utils/                      # Logging and auxiliary tools
|- multi_scene_train.py        # Main training entry
|- continue_train_reset_lr.py  # Continue-training entry
|- requirements.txt
`- full-environment.txt
```

## Installation

### Environment

- Python 3.10+ is recommended
- the packaging-time environment snapshot is stored in `full-environment.txt`

### Setup

```bash
git clone https://github.com/BohanSu/UniGeo.git
cd UniGeo

pip install -r requirements.txt
mkdir -p ckpts data logs
```

## External Assets and Local Paths

The public configs assume the following local structure:

- pretrained backbone at `ckpts/dino_mpda_vit_b_lupb.pth`
- datasets under `data/`
- outputs written to `logs/`

If your local layout differs, edit:

- `MODEL.PRETRAIN_PATH`
- `DATASETS.ROOTS`
- `OUTPUT_DIR`

in the config file you plan to use.

For workflows that rely on cached geometry artifacts from older runs, you can also set:

```bash
export VERSREID_DATA_ROOT=/path/to/data
```

## Expected Dataset Folders

- `data/MLR-CUHK03/`
- `data/Market-1501/`
- `data/MSMT17_V2/`
- `data/Celeb-reID/`
- `data/prcc/`
- `data/Occluded-DukeMTMC-Dataset/Occluded_Duke/`
- `data/SYSU-MM01/`
- `data/AG-ReID.v2/`
- `data/uavhuman/`

## Training

### Main UniGeo Training

Recommended launch for the public V12 dynamic model:

```bash
torchrun --nproc_per_node=1 multi_scene_train.py \
  --config_file configs/ReID-Bank-V12-Dynamic.yml \
  MODEL.DIST_TRAIN True \
  MODEL.DEVICE_ID "['0']"
```

### Single-GPU Non-DDP Local Run

```bash
python multi_scene_train.py \
  --config_file configs/ReID-Bank-V12-Dynamic.yml \
  MODEL.DIST_TRAIN False \
  MODEL.DEVICE_ID "['0']"
```

Adjust `MODEL.DEVICE_ID` and `--nproc_per_node` to match your machine.

## Reproduction Presets

| Goal | Config | Helper Script |
| --- | --- | --- |
| Main public dynamic model | `configs/ReID-Bank-V12-Dynamic.yml` | run `multi_scene_train.py` directly |
| Controlled reproduction | `configs/ReID-Bank-V12-Dynamic-ReproLocked.yml` | `scripts/run_v12_repro_locked.sh` |
| Historical main-log match | `configs/ReID-Bank-V12-Dynamic-FromOrigLog.yml` | `scripts/run_v12_repro_legacy_match.sh` |

### Controlled Reproduction

```bash
bash scripts/run_v12_repro_locked.sh
```

### Historical Main-Log Style Reproduction

```bash
bash scripts/run_v12_repro_legacy_match.sh
```

Additional rerun and diagnostic utilities are available under `scripts/`, including checkpoint comparison and rebuttal-oriented verification helpers.

## Documentation

- `docs/REPRODUCTION.md`: config-level reproduction notes for the V12 dynamic line
- `docs/GITHUB_PACKAGE_NOTES.md`: what changed when the internal archive was repackaged for GitHub

## Notes

- This repository was rebuilt from a larger internal submission archive.
- Configs were rewritten to use repository-relative `data/`, `ckpts/`, and `logs/` paths.
- Large historical artifacts were intentionally removed before public release.
- Some diagnostic scripts still reflect historical workflows, but the main public entry points are the configs and scripts listed above.

## Citation

If you find this repository useful, please cite:

```bibtex
@inproceedings{su2026unigeo,
  title={Reliability-Aware 3D Geometric Injection for Universal Person Re-identification},
  author={Su, Bohan and Wang, Jiashuo and Liu, Fangyi and Ye, Mang},
  booktitle={European Conference on Computer Vision (ECCV)},
  year={2026}
}
```

## License

This project is released under the MIT License. See [LICENSE](LICENSE) for details.
