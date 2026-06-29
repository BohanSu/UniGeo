# Reproduction Notes

This package keeps the three configs that matter for the UniGeo V12 dynamic line.

## 1. Main Training Config

Use:

`configs/ReID-Bank-V12-Dynamic.yml`

This is the public mainline config for the dynamic dual-stream model.

Example:

```bash
python multi_scene_train.py \
  --config_file configs/ReID-Bank-V12-Dynamic.yml \
  MODEL.DEVICE_ID "['0']" \
  OUTPUT_DIR logs/ReID-Bank-DualStream-V12-Dynamic
```

## 2. Historical Main-Log Match

Use:

`configs/ReID-Bank-V12-Dynamic-FromOrigLog.yml`

Helper script:

`scripts/run_v12_repro_legacy_match.sh`

This config keeps the historical V12 dynamic settings while replacing machine-specific absolute paths with repository-relative defaults.

## 3. Controlled Reproduction

Use:

`configs/ReID-Bank-V12-Dynamic-ReproLocked.yml`

Helper script:

`scripts/run_v12_repro_locked.sh`

This path is better when you want a cleaner rerun with tighter runtime control instead of mimicking every historical environment detail.

## Expected External Inputs

Before running, check:

- `DATASETS.ROOTS` in the chosen config
- `MODEL.PRETRAIN_PATH` in the chosen config

Local artifact directories:

- `data/`
- `ckpts/`
- `logs/`

## Historical Result Reference

The original integrated workspace kept:

- the historical main run log for the dynamic V12 model
- reproduced checkpoint directories with `transformer_model_only_180.pth`
- rebuttal summaries derived from those reproduced checkpoints

This GitHub package intentionally excludes those large artifacts and keeps only lightweight notes and scripts.
