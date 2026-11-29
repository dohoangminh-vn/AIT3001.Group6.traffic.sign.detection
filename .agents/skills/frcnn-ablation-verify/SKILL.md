---
name: frcnn-ablation-verify
description: >-
  Use when editing, debugging, or adding features to the Faster R-CNN / SAHI
  pipeline, configs, or ablation runs (F0-F5) in this traffic sign detection
  project, to run standardized unit tests, CPU smoke verification, and Kaggle
  runner consistency checks.
---

# Faster R-CNN & Pipeline Verification Skill

Use this runbook after modifying `src/`, `configs/base.yaml`, `configs/frcnn_baseline.yaml`, or `scripts/04_train_frcnn.py` – `07_analyze_and_demo.py`.

## Steps

1. **Run unit tests** (via project `.venv`):
   ```powershell
   .venv\Scripts\pytest.exe -v
   ```
   Fix all failures before proceeding.

2. **Run CPU smoke test** (when training/model/dataset/config changed):
   ```powershell
   .venv\Scripts\python.exe scripts/04_train_frcnn.py --smoke
   ```
   Verify that config loading (`_base_` inheritance + CLI overrides), forward/backward pass, and checkpoint/eval hooks complete cleanly without errors.

3. **Check ablation & Kaggle runner alignment**:
   - Confirm CLI override keys in `configs/frcnn_baseline.yaml` comments (`F0`..`F5`) match actual keys parsed by `scripts/04_train_frcnn.py`.
   - If new CLI flags or config keys were added for GPU training, check whether `notebook/03_kaggle_frcnn_runner.ipynb` should be updated to stay in sync.

4. **Check `git status`**:
   - Ensure no untracked artifacts (`runs/`, `outputs/`, `wandb/`, `*.pth`) pollute tracked files.

