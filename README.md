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

For direct top-1 ADE/FDE training, use
`--config config/training/joint_full_mlp_top1.json` instead. This adds selected-path
error to CE and best-path regression and selects checkpoints by 6-second top-1
ADE, then FDE, then miss rate. See the [training guide](training/README.md#optional-direct-top-1-loss).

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

To evaluate Autoware SIMPL on the same prepared dataset:

```bash
cmake -S . -B build
cmake --build build --target simpl_scene_adapter -j4
.venv-original/bin/python scripts/evaluate_autoware_simpl.py \
  --split test --output reports/autoware_test.json \
  --reference-report reports/full_mlp_test.json
```

`--reference-report` must describe the **same split** (use a test report for
`--split test`); omit it for standalone evaluation. Coverage exclusions are
reported explicitly. The adapter uses pose yaw, native 8-state history, and no
parked override or score filtering. Its ONNX path comes from `config/experiment.json`.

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

## Artemis bag visualization

The default viewer follows the prediction-ml Rerun layout: a movable 3D camera,
colored tracked boxes and paths, lane boundaries/centerlines, and white future
tracker paths. Only the highest-probability mode is displayed by default.
There are no uncertainty ellipses, probability labels/styling, or consensus paths.
Future tracker positions are a reference, not annotated ground truth.

Install the viewer separately from the model environment (Rerun requires NumPy 2):

~~~bash
python3 -m venv .venv-viz
.venv-viz/bin/pip install -r requirements-viz.txt
~~~

Run selected models directly on a raw Artemis bag, then open the recording:

~~~bash
source /opt/ros/jazzy/setup.bash
source /home/kyle/aUToronto/artemis_ws/install/setup.bash

.venv-original/bin/python scripts/render_bag_predictions.py 15 \
  --model original --model finetuned --device cpu \
  --start 20 --duration 15 \
  --output reports/visualizations/manual15.rrd --play
~~~

Replace 15 with a full MCAP/bag path; use --device cuda when available.
Other models: --model centerline, --model autoware=PATH_TO_ONNX, or --model cv.
Models run offline on causal inputs; the reader continues afterward to collect
future reference positions. No ROS bag playback or RViz is required.
Autoware and centerline require their existing compiled C++ adapters.
Use --model finetuned=PATH_TO_CHECKPOINT to choose different weights.

Each run saves a .rrd, forecast cache, and JSON metadata. Open a saved recording:

~~~bash
.venv-viz/bin/python -m rerun reports/visualizations/manual15.rrd
~~~

Reuse forecasts without running models:

~~~bash
.venv-original/bin/python scripts/render_bag_predictions.py \
  --cache reports/visualizations/manual15.frames.jsonl.gz \
  --display-models original finetuned --top-k 1 \
  --output reports/visualizations/manual15_replay.rrd --play
~~~

--top-k 6 shows more modes with the same fixed styling. --track-id ID focuses
forecasts on one track; --no-show-labels hides IDs/speeds.
--fps 30 controls display sampling; --sample-hz 5 controls inference sampling.
Boxes and camera are interpolated for smooth display; forecasts and reference
paths retain their actual cutoff. Disable display interpolation with
--no-smooth-motion --no-smooth-camera.

Use .mp4 output with --style light for the plain 2D BEV video exporter.
The camera follows ego and keeps its heading pointing up by default. Predictions
are dashed; future tracker paths are solid. Use --camera world to preserve map axes.
--track-id overrides ego centering to follow the selected track.
The explicitly selected legacy --style dark retains its older analysis overlays.
MP4 needs FFmpeg; --play uses ffplay. Existing files require --overwrite.

## Important details

- Training targets are future tracker positions, not manually annotated ground truth.
- Current train/validation/test partitions come from one drive; they are not independent sessions.
- Use new dataset/run directories after changing data, configuration, or predictor source.
  Resume continues the same experiment; it does not initialize training on a new dataset.
- Raw LoRA checkpoints require the joint evaluator. Export native merged weights
  before using the ROS loader or native AV2 runner.
- `prediction_benchmark` is a compatibility symlink to this checkout. Keep it while
  existing environments and ROS launch defaults still refer to that path.

## Watch test-bag camera footage

```bash
source /opt/ros/jazzy/setup.bash
python3 scripts/play_bag_video.py 48
```

Use a bag number from 48–55 or a full MCAP path. This opens `ffplay`; Space pauses
and `q` quits. Requires FFmpeg and the system Python with `rosbag2_py`. No camera
message package or ROS topic playback is needed. `--check` decodes without a window.

## Export fine-tuned weights for Artemis

```bash
.venv-original/bin/python scripts/export_joint_checkpoint.py \
  --checkpoint training_runs/original_joint_lora_r4_full_mlp_6s_v1/best.pt \
  --output-dir checkpoints/my_native_export --devices cpu cuda
```

The exporter copies the source checkpoint before merging into a separate native
`model.pt`. It checks unchanged source/base hashes and prediction parity through
the ROS loader on real training scenes, individually and as a ragged batch.
Output directories are never overwritten. See `verification.json` for results.

The verified epoch-19 export is
`checkpoints/original_joint_lora_r4_full_mlp_6s_v1_native_v2`.
After sourcing ROS and the rebuilt Artemis workspace, run:

```bash
ros2 launch simpl_original simpl_original.launch.py use_finetuned_model:=true use_sim_time:=true
```

In another sourced terminal:

```bash
ros2 launch simpl_original visualization.launch.py use_sim_time:=true top_k_modes:=1
```

Replay a bag with `--clock` and tracking, odometry, local map, and TF topics.
Tracking-triggered inference is now the default. Use `use_sim_time:=false` for live operation.

The Artemis ROS package source now lives in `artemis/prediction_simpl`; its ROS
name remains `simpl_original`. Active reader configs use the new path. A legacy
source symlink keeps archived dataset paths valid, and joint-training resume
accepts this verified path relocation while still rejecting other code/data changes.

## Deployment parity audits

The development-only tools are in benchmark/validation, separate from the ROS
deployment package. Source ROS and the Artemis workspace before running them;
the preprocessing audit also needs the existing AV2/reference environment.

~~~bash
.venv-original/bin/python -m benchmark.validation.preprocessing_validation --device cpu --output reports/preprocessing_parity.json
.venv-original/bin/python -m benchmark.validation.inference_validation --device cpu --output reports/inference_parity.json
~~~

Use --reference-run to select saved native AV2 inputs, and --checkpoint-path to
select native weights. Existing output reports are never overwritten.
