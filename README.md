# Prediction Lab

Fine-tune Original SIMPL on Artemis tracking data and compare motion predictors
on Argoverse 2 (AV2). Training and evaluation use a **6-second horizon**.
Datasets, environments, and model weights are kept outside Git.

## Setup

Use Ubuntu with Python 3.12, ROS 2 Jazzy, and a built Artemis workspace. CUDA is
required for the commands below; use `--device cpu` for CPU execution where supported.

```bash
cd /home/kyle/aUToronto/prediction_lab
source /opt/ros/jazzy/setup.bash
source /home/kyle/aUToronto/artemis_ws/install/setup.bash
```

If `.venv-original` and `external/SIMPL` already exist, reuse them. Otherwise:

```bash
mkdir -p external
git clone https://github.com/HKUST-Aerial-Robotics/SIMPL.git external/SIMPL
git -C external/SIMPL checkout --detach 2a33314c92f42feee2b1b1b863f394672cd23eca
python3 -m venv .venv-original
.venv-original/bin/python -m pip install \
  --extra-index-url https://download.pytorch.org/whl/cu124 \
  -r requirements-original-lock.txt
```

Obtain the original SIMPL checkpoint separately and set its path and SHA-256 in
`config/original_model.json`. The expected file is
`external/SIMPL/saved_models/simpl_av2_bezier_ckpt-fix.tar`.
On WSL, add `/usr/lib/wsl/lib` to `LD_LIBRARY_PATH` if CUDA libraries are not found.

## Train

The prepared dataset is `datasets/manual_scenes_full_v1`. See the
[training guide](training/README.md) to prepare data or change the split.

Train rank-4 Q/V LoRA, the entire trajectory MLP, and the entire scoring MLP:

```bash
.venv-original/bin/python scripts/train_joint_simpl.py \
  --config config/training/joint_full_mlp.json --device cuda
```

This configuration runs 20 epochs without early stopping. The learning-rate
scheduler remains active. Output:
`training_runs/original_joint_lora_r4_full_mlp_6s_v1/`.
Use `--output training_runs/my_run` for a new run directory.

Resume an interrupted run using its saved configuration and optimizer state:

```bash
.venv-original/bin/python scripts/train_joint_simpl.py \
  --resume training_runs/original_joint_lora_r4_full_mlp_6s_v1/last.pt
```

Checkpoints and reports:

| File | Purpose |
|---|---|
| `best.pt` | Best validation model: lowest top-1 miss rate, then FDE, then ADE |
| `last.pt` | Latest model, optimizer, scheduler, and RNG state for resume |
| `history.json` | Per-epoch losses and validation metrics |
| `summary.json` | Final results, written when training finishes |
| `run.json` | Configuration and provenance |

The pretrained model competes as epoch 0. Checkpoints have SHA-256 sidecars.
Training displays progress bars; `--progress` forces them and `--no-progress`
disables them. A quick implementation check uses `--smoke --smoke-scenes 2`;
smoke runs do not select a validation-best checkpoint.

## Evaluate a checkpoint

```bash
.venv-original/bin/python scripts/evaluate_joint_checkpoint.py \
  --checkpoint training_runs/original_joint_lora_r4_full_mlp_6s_v1/best.pt \
  --split val --device cuda \
  --output reports/full_mlp_validation.json
```

Use `--split test` only for final evaluation after model choices are settled.
Evaluation defaults to 6 seconds. Top-1 means the highest-probability mode;
a miss means FDE exceeds 2 m. Oracle minADE/minFDE are reported separately.
Use a new output filename when repeating evaluation.

## AV2 benchmarks

Set dataset, Artemis, and ONNX paths in `config/experiment.json`.
The C++ predictors additionally require the existing benchmark environment
(`.venv`), built Artemis dependencies, and ONNX Runtime. To create `.venv`,
install `requirements-lock.txt` in a Python virtual environment.

```bash
.venv/bin/python scripts/build_predictors.py
.venv/bin/python scripts/run_benchmark.py \
  --subset pilot --run-dir runs/pilot_predictions \
  --predictor centerline="$PWD/build/centerline_adapter" \
  --predictor simpl="$PWD/build/simpl_adapter"
.venv/bin/python scripts/score_benchmark.py runs/pilot_predictions \
  --output-dir results/pilot
```

Run pretrained Original SIMPL on the same saved scenarios:

```bash
.venv-original/bin/python scripts/run_original_benchmark.py \
  --base-run runs/pilot_predictions --run-dir runs/original_pilot
.venv-original/bin/python scripts/score_benchmark.py runs/original_pilot \
  --output-dir results/original_pilot
```

Render SIMPL/centerline comparison videos from saved predictions (`ffmpeg` required):

```bash
.venv/bin/python scripts/render_comparison_video.py runs/pilot_predictions \
  --horizon-s 6 --moving-only --limit 3 \
  --output-dir results/pilot/videos
```

## Important details

- Training targets are future tracker positions, not manually annotated ground truth.
- Current train/validation/test partitions come from one drive; they are not independent sessions.
- Use new dataset/run directories after changing data, configuration, or predictor source.
  Resume continues the same experiment; it does not initialize training on a new dataset.
- LoRA checkpoints require the joint evaluator. The existing ROS loader and native AV2
  runner do not directly load these checkpoints; merged export/integration is still needed.
- `prediction_benchmark` is a compatibility symlink to this checkout. Keep it while
  existing environments and ROS launch defaults still refer to that path.
