# Fine-tuning Original SIMPL on Artemis tracking

The first stage inventories data and establishes the project structure. The
second adds causal offline input reading and separate label observations for
the manual-driving bags. Step 3 joins quality-filtered future targets to saved
observed-only scenes, with explicit session assignments. Step 4 adds the
trainable model adapter; step 5 adds scoring-head training and evaluation.

## Inventory the downloaded bags

Run in Ubuntu with the ROS message definitions available:

```bash
source /opt/ros/jazzy/setup.bash
source /home/kyle/aUToronto/artemis_ws/install/setup.bash
cd /home/kyle/aUToronto/prediction_lab

.venv-original/bin/python scripts/inventory_artemis_bags.py
```

The default config recursively discovers every MCAP under `../data/rosbags`,
groups split files described by `metadata.yaml`, and samples up to 500 tracking
messages per bag. There is no ROS playback. An existing output is protected;
pass `--overwrite` to refresh it.

```bash
# Refresh the initial report.
.venv-original/bin/python scripts/inventory_artemis_bags.py --overwrite

# Inspect another download location, keeping a separate report.
.venv-original/bin/python scripts/inventory_artemis_bags.py \
  --bag-root /path/to/rosbags \
  --output reports/another_inventory/inventory.json

# Inspect schemas and metadata without scanning tracking messages.
.venv-original/bin/python scripts/inventory_artemis_bags.py \
  --scan metadata --output reports/metadata_inventory/inventory.json

# Optional full tracking scan and whole-file SHA-256 hashes.
# This may read hundreds of GB; neither is needed for the first inventory pass.
.venv-original/bin/python scripts/inventory_artemis_bags.py \
  --scan full --hash-mode full \
  --output reports/full_training_inventory/inventory.json
```

Relative config paths resolve against the checkout, not the shell's working
directory. Override candidate topics, provisional session groups, sampling
limits and estimate thresholds in `config/training/artemis_inventory.json`.
Collection dates conservatively group related bags; inspect those groups before
creating train/validation/test splits. No random window-level splits are made.

The report contains:

- Source file sizes, times, fingerprints, duration and recorded message counts.
- Tracking, odometry, map and TF topic availability and candidate selection.
- Embedded schemas compared with installed ROS fields, including nested types.
  Widened length-prefixed sequence bounds are allowed and recorded. Missing or
  reordered serialized fields are flagged instead of blindly deserializing them.
- Sampled tracking frequency, classes, track durations, source frames, duplicate
  observations, gaps, class/frame changes and large position jumps.
- Preliminary complete target-window counts using 4.9 s past plus 6 s future,
  0.5 s origin spacing and 0.25 s maximum observation gaps.

A bounded scan is a chronological prefix, not a random or representative sample.
Window counts apply only to the scan; they are not extrapolated to the bag and
are not validated training samples or distinct scene counts. Statistics use
first-seen newest states in source coordinates; no retrospective history
backfill, sample-time TF, map availability or ego readiness is validated here.
Older map schemas may require an adapter in the next stage even when tracking
is readable. A schema match does not prove semantic compatibility.

The default `sampled_sha256` hashes size and three bounded file regions. It is
deliberately distinct from `sha256`, which is present only for a full-file hash.
Final dataset preparation must use immutable source identities/full hashes before
using the data for reproducible training. Every bag has `training_ready: false`
until scene construction and parity checks exist. Inspection errors produce a
nonzero exit code; reported compatibility blockers remain inventory results.

## Project layout

- `training/data/`: inventory, causal bag reading, targets and scene loaders.
- `training/models/`: trainable upstream SIMPL adapter.
- `training/losses.py`, `evaluation.py`, `runner.py`, `checkpoints.py`: scoring
  objectives, top-1 metrics, training orchestration and checkpoint persistence.
- `config/training/`: versioned data and experiment definitions.
- `datasets/`, `checkpoints/`, `training_runs/`: generated artifacts ignored by Git.
- `benchmark/`: existing metrics, baselines and visualization, with no package rename.

The original checkpoint and upstream source stay under ignored `external/`.
`config/original_model.json` resolves their paths relative to the project.
The original ROS node can continue using its existing default path through the
`prediction_benchmark` symlink; a caller can also set `benchmark_root` to
`/home/kyle/aUToronto/prediction_lab`. No Artemis code change is needed for this
stage. The local directory/project rename does not rename the GitHub repository.

## Read the manual driving bags and audit input parity

The step-2 default selection is only October 28 manual-driving bags 0, 15 and 28.
Large recordings and their older map schemas are deferred. Use the same sourced
Ubuntu environment as the inventory:

```bash
source /opt/ros/jazzy/setup.bash
source /home/kyle/aUToronto/artemis_ws/install/setup.bash
cd /home/kyle/aUToronto/prediction_lab

.venv-original/bin/python scripts/audit_manual_bag_reader.py

# Choose a new report directory or explicitly refresh generated outputs.
.venv-original/bin/python scripts/audit_manual_bag_reader.py --overwrite

# Audit only one manual-driving bag.
.venv-original/bin/python scripts/audit_manual_bag_reader.py \
  --bag-pattern '*manual_driving_15*' \
  --output reports/manual_reader_15
```

The configuration is `config/training/manual_reader.json`. Defaults match the
original ROS node: odom working frame, `/map/local`, `/odom`, native 50-state
history, one-microsecond timestamp tolerance and 0.5 s spacing between requested
cutoffs. Every selected-topic message is processed even between cutoffs.

The reader checks embedded message layouts, reads events in recorded receive
order and rejects decreasing receive timestamps. It reuses the checked Artemis
`HistoryStore`, `RosHistoryAdapter`, `LaneletMapAdapter` and `build_payload`
implementations directly. Recorded map coordinates already belong to their
header frame; `frame_from_map` is preserved as metadata, without a second
transform. Odometry child-frame velocities and sample-time TF follow the ROS
adapter's existing conventions.

There are two time coordinates: availability is the recorded receive time/event
index, while each model history grid ends at the tracking message's header
epoch. TF lookup uses observation timestamps and only transforms received so
far. TF interpolation may use an already received later-stamped transform,
matching the ROS node; unseen events are never preloaded. Samples after the
tracking epoch, beyond the configured precision tolerance, cannot enter the
actor/ego input grid. Later ego/map/TF arrivals and repeated pose revisions do
not repair or change an earlier captured input.

`OfflineBagReader.frames()` yields detached `CutoffFrame` records containing
readiness, availability, history snapshot, active map and observed-only payload.
An optional separate `label_sink` receives first-seen newest accepted tracker
positions, with bag/track/generation identity and observation/availability times.
No labels, future references or paths are passed to model preprocessing. These
are raw pseudo-label observations: segmentation, quality filtering, interpolation,
future masks and train/validation/test splits belong to step 3.

The audit instantiates the production ROS node with weight loading replaced by
upstream feature-construction helpers. It feeds the same messages directly into
the real callbacks, without spinning an executor or running inference. At every
selected cutoff it checks exact snapshot, map, readiness and payload agreement.
At three points spread across each bag it also compares the complete native
feature batch against the production worker-preparation path, including actor
and lane tensors, RPE, coordinate anchors, actor IDs and masks. A report fails if
it cannot obtain all three prepared batches. This checks preprocessing parity,
not real-time scheduling, publication coverage or forecast accuracy.

Outputs under `reports/manual_reader/` are ignored by Git:

- `summary.json` and per-bag reports: pass/fail, diagnostics, full source-bag
  SHA-256 hashes, reader/ROS source hashes and exact feature-parity results.
- `*.observed_input.json`: an example observed-only payload and map metadata.
- `*.label_observations.jsonl`: separate tracker-position streams; these are not
  ready-to-train scenarios.

The reader verifies that source file size and modification time remain unchanged
during reading and full hashing. It does not alter the bags or Artemis sources.
Existing cached results, checkpoints and model outputs are not overwritten by
this audit. For regression tests, use the sourced model environment:

```bash
.venv-original/bin/python -m unittest \
  tests.test_manual_bag_reader tests.test_training_inventory -v
```

## Prepare supervised scenes

The first corpus has been generated at `datasets/manual_scenes_v1`. To prepare a
new version after reviewing configuration, use a new output directory:

```bash
source /opt/ros/jazzy/setup.bash
source /home/kyle/aUToronto/artemis_ws/install/setup.bash
cd /home/kyle/aUToronto/prediction_lab

.venv-original/bin/python scripts/prepare_manual_scenes.py \
  --output datasets/manual_scenes_v2
```

`config/training/manual_scenes.json` defines label quality and storage settings;
`config/training/manual_splits.json` defines session groups and partitions.
Existing nonempty dataset directories are never overwritten or silently resumed.
If preparation fails, `FAILED.json` marks the directory as unusable. Resolve the
failure and select a new output directory.

Preparation verifies the passing step-2 audit, reader configuration, source code,
full bag hashes and separate label-stream hashes. It then rereads only the three
manual-driving bags through the causal reader. Future labels never enter that
reader or native preprocessing. Each ready input is validated by the original
feature-construction path without loading checkpoint weights. The observed input
hash is preserved through target construction, map deduplication and shard reload.

Each scene contains one observed actor/map context and supervised targets for
multiple actors. Targets follow the exact actor order retained by native
preprocessing, including an explicitly masked ego context row. Each actor has:

- 60 future xy positions at offsets 0.1 through 6.0 s, in the input working frame.
- An explicit per-step validity mask, actor-level `train_mask`, rejection reasons,
  reference-segment identity and track-generation/encounter identity.
- Past-only motion category and history diagnostics, including path length,
  one-second displacement and tracker-reported speed.

Future positions are interpolated only between observations in the same quality
segment. There is no endpoint hold, extrapolation or joining across track
generations, class changes, long gaps or large position jumps. Invalid frames or
positions also break segments. Invalid target coordinates are zero placeholders
and must always be masked in a loss.

The defaults require at least ten available history slots and all 60 future
points for supervised actors. Inputs can still contain partially observed actors
as context, following ROS preprocessing. Actors whose history crosses a detected
quality break are not supervised. Scenes with no eligible targets are skipped;
other masked actors remain context in retained scenes. The token limit remains
512, matching the reader/ROS configuration, and overflowing scenes are reported
rather than silently trimmed.

Optional partial-future supervision is available by setting
`quality.require_full_future` to false and choosing `min_future_steps`. The masks
and effective horizon are retained. A later training adapter must honor those
masks and account for shorter ranking horizons; a partial future is not a full
six-second target.

Moving, stationary and unknown-motion targets are all retained. Motion labels
use observed history only, with the existing 1 m over 1 s convention. When a
reviewed training partition exists, sampling weights balance class/motion buckets
and then encounters within each bucket; repeated windows from one encounter
share its weight. Weights have training-set mean one and do not use validation
or test examples. Small buckets, such as the initial bus examples, should be
reviewed before enabling weighted sampling. No sampler or optimizer runs here.

### Session splits

The three manual-driving bags are conservatively one collection group. The
default split plan leaves all scenes `unassigned` and `reviewed: false`.
Preparation succeeds, but `training_ready` is false until there are reviewed,
nonempty training and independent validation partitions with no unassigned
scenes. A final test partition is recorded separately if available.

Each bag must match exactly one declared session group. That group has one split;
its complete bags, overlapping history/future windows and tracked encounters
stay together. There is no random window split or automatic bag-file holdout.
Recorded session identities still need human review: track IDs alone cannot
identify the same physical encounter across separate bags. An independent new
drive is preferred; changing group names does not establish independence.

The dataset loader rejects unreviewed datasets by default. Explicit inspection
of the current corpus is supported without implying it is a validated training
and evaluation split:

```python
from training.data.scene_dataset import iter_scenes

for scene in iter_scenes("datasets/manual_scenes_v1", allow_unreviewed=True):
    inputs = scene["input"]             # Restored observed-only map and actors.
    targets = scene["targets"]["actors"] # Separate labels, masks and quality flags.
    break
```

### Artifacts and initial result

Generated datasets are ignored by Git. Each version contains:

- `manifest.json`: configuration, source provenance, session assignments, counts,
  rejection diagnostics, shard/map hashes and training-readiness status.
- `shards/*.jsonl.gz`: compressed scene records with observed inputs and separate
  targets. `maps/*.json.gz` stores deduplicated map geometry by content hash.
- `sampling.json`: training-only balancing weights, empty for the unassigned
  initial corpus. Evaluation and inspection weights default to one.
- `validation.json`: full shard reload and exact observed-input digest checks.
- One diagnostic preview per bag, showing observed history, future tracker
  positions, cutoff and map context. Examples are selected by displacement for
  inspection, not as evidence of model accuracy.

The initial run produced 464 scenes and 5,400 eligible actor windows: 1,038 from
bag 0, 3,009 from bag 15 and 1,353 from bag 28. Thirteen input scenes exceeded the
native token cap, three lacked initial inputs and 96 had no eligible supervised
targets. The remaining 464 all passed serialization/input-identity validation.
Targets are noisy tracker pseudo-labels, not independent ground truth, and
overlapping actor windows are not independent examples.

```bash
.venv-original/bin/python -m unittest tests.test_training_scenes -v
```

## Trainable original model adapter

Step 4 provides `training/models/original.py` and
`training/data/torch_dataset.py`. The pinned upstream checkout stays clean, and
the source checkpoint hash is checked before loading. The adapter supports the
native 50-observation, 48-encoder-slot, six-mode, six-second contract; input
ablation settings are rejected. Choose CPU or CUDA when constructing the adapter;
the upstream implementation contains device-specific non-buffer tensors, so do
not move an already constructed adapter to another device using `.to()`.

`OriginalSceneCollator` prepares features using only the observed input, then
attaches targets by track ID in native model order. It converts working-frame
future positions to scene coordinates and then actor-local coordinates using the
same anchors as inference. Invalid points remain masked zero placeholders,
ego remains context-only, sample weights are explicit and future-yaw loss is
disabled. The collator holds no checkpoint or model weights and supports scenes
with different actor and lane counts. Target labels never enter actor, map or
relative-pose feature construction.

`TrainableOriginalSimpl` is a PyTorch module with these modes:

- `frozen`: all model weights are frozen for inference parity checks.
- `score_head`: only `pred_net.cls` parameters are trainable. Calling `.train()`
  keeps frozen encoders, fusion, shared mode projection and trajectory regression
  in evaluation mode, preserving their normalization/dropout behavior.
- `full`: exposes all parameters for native-gradient verification and later
  experiments. This does not enable LoRA or start a fine-tuning run.

Forward results expose per-scene probabilities, actor-local trajectories,
auxiliary outputs and raw scorer logits. A temporary hook captures logits before
the existing softmax without replacing the upstream decoder. Gradients are
preserved; `world_predictions()` converts paths back to the working frame.

The streaming `SceneDataset` preserves artifact checks and the reviewed-split
guard. An explicit `allow_unreviewed_for_smoke=True` flag allows development
checks on the current unassigned corpus, without making it a validated training
split. Normal training must use reviewed partitions. Start with `num_workers=0`;
parallel preprocessing performance is not benchmarked by this stage.

```python
from torch.utils.data import DataLoader
from training.data.torch_dataset import SceneDataset
from training.models.original import OriginalSceneCollator, TrainableOriginalSimpl

# Development inspection only while the corpus remains unassigned.
dataset = SceneDataset("datasets/manual_scenes_v1", split="unassigned",
                       allow_unreviewed_for_smoke=True)
adapter = TrainableOriginalSimpl(device="cpu", trainable="score_head")
collator = OriginalSceneCollator(adapter.helper)
loader = DataLoader(dataset, batch_size=2, collate_fn=collator, num_workers=0)
batch = next(iter(loader))
output = adapter(batch)
# output.logits and batch["TRAJS"] feed training.losses.RankingLoss.
```

The source model's native state dictionary is `adapter.model.state_dict()`.
Use those unprefixed network keys for checkpoints intended for the existing ROS
loader, rather than the wrapper's `adapter.state_dict()`. The step-5 runner
saves those native keys; deployment/export remains a later stage.

### Frozen parity and gradient audit

```bash
source /opt/ros/jazzy/setup.bash
source /home/kyle/aUToronto/artemis_ws/install/setup.bash
cd /home/kyle/aUToronto/prediction_lab

.venv-original/bin/python scripts/validate_original_training_adapter.py \
  --allow-unreviewed \
  --output reports/original_training_adapter/validation_new.json

.venv-original/bin/python -m unittest tests.test_original_training_adapter -v
```

The audit uses one scene from each manual bag by default and compares native
features and frozen outputs with the existing benchmark and production ROS
inference paths. Features must match exactly. Numerical tolerances are 1e-6 for
probabilities, 5e-5 m for local paths, 2e-3 m for working-frame paths and 2e-4 m
for target coordinate roundtrips. Working-frame float32 precision is relevant
for the kilometre-scale odom coordinates in bags 15 and 28.

It also checks multi-scene batching, raw logits, a temporary scoring-head SGD
step, exact preservation of all candidate paths, exact in-memory checkpoint
reload and full-model gradients through the native masked loss. The scorer
step uses best-ADE cross-entropy only as a gradient diagnostic. The native smoke
loss disables yaw and does not apply sample weights. Neither is the chosen
weighted top-1 training objective: that is step 5. These checks are not an
accuracy experiment or a fine-tuning run; source weights remain unchanged and
no adapted checkpoint is saved.

## Implementation status

1. Completed foundation: project rename, structure and inventory.
2. Completed for manual-driving bags: causal offline reader and ROS input parity.
3. Completed scene generation, masks, quality diagnostics and session-split machinery;
   current manual collection remains unassigned pending independent split review.
4. Completed trainable original-model adapter, actor-local targets, ragged batching,
   frozen-model parity and temporary gradient/optimizer smoke checks.
5. Completed scoring-head training, weighted ranking objectives, top-1 evaluation,
   checkpoint selection and resume; held-out training awaits reviewed splits.
6. LoRA/decoder adaptation, retention evaluation and deployable checkpoint export.

Use future tracker positions as pseudo-labels, retain all six modes, keep AV2
validation out of training, and hold out complete sessions before creating
overlapping forecast windows. No split is selected automatically from the date
groups in the inventory.

## Scoring-head fine-tuning

`config/training/score_head.json` defines the step-5 experiment. Only
`pred_net.cls` is updated. Encoders, fusion, shared mode features and trajectory
regression remain frozen in evaluation mode, so the six candidate paths stay
unchanged. This stage does not apply LoRA.

The default loss ranks each actor's six modes using the mean of five-second ADE
and FDE. Those detached errors form soft targets:
`q = softmax(-(.5 * ADE + .5 * FDE) / temperature_m)`, with a default temperature
of 1 m. Weighted cross-entropy trains the raw scoring logits against `q`.
Saved training-only actor weights are applied, and the loss is divided by the
eligible actor count, preserving weight effects even in singleton batches.
Invalid targets and masked actors are excluded; complete five-second futures
are required by default. There is no trajectory regression loss.

Alternative `loss.objective` values are `hard_best_ce`, `expected_error` and
`native_margin`. The last reproduces the upstream unscaled classification
margin term with its FDE gates, without the trajectory/yaw loss. Batches with
no active supervision are skipped, including their optimizer step.

### Development check on the current corpus

Use the sourced Ubuntu environment shown above. The current corpus is
unassigned, so use the explicitly marked smoke mode for development:

```bash
.venv-original/bin/python scripts/train_original_simpl.py \
  --smoke --device cpu --output training_runs/score_head_smoke_new

# Extend the total epoch limit and resume at the previous epoch boundary.
.venv-original/bin/python scripts/train_original_simpl.py \
  --smoke --device cpu \
  --resume training_runs/score_head_smoke_new/smoke_last.pt --epochs 3
```

Smoke mode takes a small deterministic subset from training/unassigned bags,
never validation or test bags. It writes `smoke_last.pt` and in-sample debug
metrics, with no best-checkpoint selection or held-out performance claim.
These smoke weights are development artifacts, not deployment candidates.
The stage-5 check completed three epochs (nine optimizer steps) on six scenes,
including a checkpoint resume, with the frozen backbone unchanged.

### Reviewed training and validation

First review session independence and prepare a new dataset with nonempty
training and validation partitions. Update `dataset` in the experiment config
to that artifact. The current default dataset is deliberately rejected for
normal training, before loading the model or creating a run directory.

```bash
.venv-original/bin/python scripts/train_original_simpl.py \
  --config config/training/score_head.json --device cuda \
  --output training_runs/original_score_head_run1

.venv-original/bin/python scripts/train_original_simpl.py \
  --config config/training/score_head.json --device cuda \
  --resume training_runs/original_score_head_run1/last.pt --epochs 30
```

AdamW, gradient clipping, a validation plateau learning-rate scheduler and early
stopping are configured in the JSON. Deterministic bounded shuffling changes by
epoch. Resume restores optimizer, scheduler, RNG, history and best-model state;
it supports epoch boundaries rather than partial batches. Only the output path
and total epoch limit may change; data, code, device, seed and objective must
match. `best.pt` is evaluation-only; resume from `last.pt`.

Terminal runs show batch progress for baseline validation, training and
validation, with the epoch number, running loss, elapsed time and ETA. Bars
automatically turn off when stderr is redirected; use `--progress` to force
them on or `--no-progress` to keep only epoch summaries. These display flags
can change when resuming a run.

Selection compares five-second top-1 miss rate, then FDE, then ADE. The frozen
baseline is evaluated first and competes as epoch zero, so a worse adapted
checkpoint does not replace it. Validation never updates weights, and test
scenes are excluded from training and selection. Optional `selection.class_id`
and `selection.motion` restrict the selection cohort.

Normal runs write `run.json`, `baseline_validation.json`, `history.json`,
`summary.json`, `last.pt` and `best.pt`, with SHA-256 checkpoint sidecars. Runs
record dataset/configuration/code identity and verify frozen-state preservation.
Existing run directories require explicit resume. Source weights are unchanged.

### Evaluate a checkpoint

```bash
.venv-original/bin/python scripts/evaluate_original_checkpoint.py \
  --config config/training/score_head.json --device cuda --split val \
  --checkpoint training_runs/original_score_head_run1/best.pt \
  --output reports/score_head_validation.json
```

Omit `--checkpoint` to evaluate the frozen source checkpoint on the same split.
Use `--split test` only for final evaluation after model selection. Development
inspection of unreviewed data or smoke weights requires `--smoke-inspection`;
only that mode permits a bounded `--max-scenes` inspection.

Reports contain top-1 ADE/FDE and miss rate at 1, 3, 5 and 6 seconds, plus oracle
errors, miss recovery and ranking diagnostics, broken down by bag, class and
motion bucket. Metrics are unweighted and use only quality-approved supervised
actors with complete futures at each horizon. Their 0.1 s target grid and
filtered cohort differ from earlier bag-wide evaluations; these reports do not
measure publication coverage or runtime latency.

The implementation is covered by analytical loss/mask tests, exact resume on a
synthetic fixture, baseline preservation and early-stopping checks, and real
manual-scene smoke/checkpoint loading. No held-out fine-tuning result is claimed
until independent session splits are reviewed.

## Expanded October 28 corpus

The additional bags 1-14 live under
`/home/kyle/aUToronto/data/rosbags/2026-10-28_manual_driving`; the existing 0, 15
and 28 remain in their original directories. Explicit bag IDs select each file
once. Existing datasets, audits and experiment configurations are preserved.

Recorded timestamps show bags 0-15 are consecutive chunks of one drive. The
user-requested training/validation split therefore uses chronological blocks:

| Partition | Bag numbers | Files |
|---|---|---:|
| Training | 0-11 | 12 |
| Temporal buffer, excluded | 12 | 1 |
| Validation | 13, 14, 15, 28 | 4 |

The source record-time gap is 104.784 s. Preparation also checks the actual
retained scene ranges, including the full 4.9 s history and 6 s future, and
requires at least a 60 s gap between partitions. Each bag is read independently:
history and targets are not stitched across file boundaries. Overlapping
windows within a partition remain allowed.

This is **same-drive temporal validation**, not independent-session validation.
Locations and physical actors may recur across the split. Reports explicitly
record `validation_scope: same_drive_temporal_holdout` and
`independent_validation: false`. The temporal blocks are not claimed to be
separate driving sessions. There is no final test partition. A separate drive
is still needed to assess generalization beyond this collection.

The prepared `datasets/manual_scenes_expanded_v1` corpus passed the 16-bag input
audit, all 2,706 scene roundtrips and the normal dataset-loader checks. Training
contains 2,011 scenes / 18,506 eligible actor windows; validation contains 695
scenes / 9,735 actor windows. The conservative retained history/future window
gap is 101.400 s. Training weights have mean one; all validation weights are
one. The manifest is marked `training_ready: true` under this temporal-holdout
policy. No fine-tuning run has been started. Full partition counts and checks
are in `reports/expanded_manual_dataset_validation.json`.

The relevant configurations are `manual_expanded_reader.json`,
`manual_expanded_splits.json`, `manual_expanded_scenes.json` and
`score_head_expanded.json` under `config/training/`. The split review notes
record the temporal policy and excluded bag. Source metadata and assignments
are recorded in `reports/expanded_manual_split.json`.

Run in the sourced Ubuntu environment described earlier:

```bash
# Input parity and separate future-label streams; no model inference.
.venv-original/bin/python scripts/audit_manual_bag_reader.py \
  --config config/training/manual_expanded_reader.json

# Prepare the immutable train/validation corpus after the audit passes.
.venv-original/bin/python scripts/prepare_manual_scenes.py \
  --config config/training/manual_expanded_scenes.json

# Start scoring-head training when dataset validation has completed.
.venv-original/bin/python scripts/train_original_simpl.py \
  --config config/training/score_head_expanded.json --device cuda
```

Audit and dataset commands protect existing outputs. For a fresh preparation,
choose new output paths in copied configurations rather than overwriting the
existing corpus. The original `manual_scenes_v1` dataset remains unassigned;
the expanded dataset has its own split manifest and training-readiness result.
