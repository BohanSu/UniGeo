# UniGeo

Clean GitHub package for the UniGeo multi-scene person re-identification codebase.

This repository was reorganized from an internal archival workspace. It keeps the runnable code, configs, and lightweight documentation, while excluding datasets, checkpoints, cached features, and large archival artifacts.

## Included

- core training and evaluation code
- UniGeo dual-stream configs
- reproduction helper scripts

## Excluded

- `data/`
- `ckpts/`
- training outputs and cached tensors
- `.pth`, `.pt`, `.npy`, `.npz`
- large archived experiment folders

## Repository Layout

- `configs/`: main training and reproduction configs
- `datasets/`, `model/`, `loss/`, `processor/`, `solver/`, `utils/`: core pipeline
- `scripts/`: training, rerun, and diagnostic helpers
- `docs/`: lightweight notes and reproduction guidance
- `logs/`: default output location for local training and evaluation runs

## Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

The original environment snapshot is also included in `full-environment.txt`.

## Expected Local Paths

By default the configs expect:

- pretrained backbone at `./ckpts/dino_mpda_vit_b_lupb.pth`
- datasets under `./data/`

Create placeholders locally:

```bash
mkdir -p ckpts data logs
```

Default dataset subdirectories:

- `data/MLR-CUHK03/`
- `data/Market-1501/`
- `data/MSMT17_V2/`
- `data/Celeb-reID/`
- `data/prcc/`
- `data/Occluded-DukeMTMC-Dataset/Occluded_Duke/`
- `data/SYSU-MM01/`
- `data/AG-ReID.v2/`
- `data/uavhuman/`

If your layout differs, edit the yaml files in `configs/`.

For cached SMPL/HMR features, you can optionally set:

```bash
export VERSREID_DATA_ROOT=/path/to/data
```

## Main Training

Main UniGeo training:

```bash
torchrun --nproc_per_node=1 multi_scene_train.py \
  --config_file configs/ReID-Bank-V12-Dynamic.yml \
  MODEL.DIST_TRAIN True \
  MODEL.DEVICE_ID "['0']"
```

Reproduction-locked rerun:

```bash
bash scripts/run_v12_repro_locked.sh
```

Historical main-log style rerun:

```bash
bash scripts/run_v12_repro_legacy_match.sh
```

## Included References

- reproduction notes: `docs/REPRODUCTION.md`
- packaging notes: `docs/GITHUB_PACKAGE_NOTES.md`

## Notes

- This package is GitHub-oriented, not a byte-for-byte dump of the original archival folder.
- Large binary artifacts were intentionally removed before packaging.
