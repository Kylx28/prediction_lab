# Training Original SIMPL

See the [main README](../README.md) for environment setup, training, resume,
and joint-checkpoint evaluation commands.

## Dataset

Current source: `/home/kyle/aUToronto/data/rosbags/2026-10-28_manual_driving_full`.
Prepared scenes: `datasets/manual_scenes_full_v1`.

| Split | Bags | Scenes | Eligible actor windows |
|---|---|---:|---:|
| Train | 0–37, excluding 30 | 6,107 | 62,537 |
| Validation | 39–46 | 1,251 | 11,206 |
| Test | 48–55 | 1,300 | 14,235 |

Bags 38 and 47 are temporal buffers. Bag 30 is excluded for unusable lane maps.
These are chronological portions of one drive, not independent-session holdouts.
Reserve test prediction metrics for final evaluation.

Each scene contains observed actors and map features. The model receives 50
observations at 0.1 s spacing; preprocessing produces 48 encoder slots. Targets
are the following 60 tracker positions at 0.1 s spacing. Future targets are
separate from model inputs. Quality filters and masks determine which actors
have valid supervision; one physical actor can occur in multiple windows.

## Prepare data

Skip this if the prepared dataset already exists and is training-ready.
After sourcing ROS and the Artemis workspace:

```bash
.venv-original/bin/python scripts/audit_manual_training_inputs.py
.venv-original/bin/python scripts/prepare_manual_scenes.py
```

Defaults are controlled by:

| Configuration | Purpose |
|---|---|
| `config/training/artemis_inventory.json` | Bag discovery and inventory |
| `config/training/manual_reader.json` | Input topics, frames, and history |
| `config/training/manual_splits.json` | Explicit split assignments |
| `config/training/manual_scenes.json` | Scene extraction, target filtering, and sampling |

For new drives, create configuration copies, assign session groups explicitly,
and build a new dataset directory. Keep whole independent drives together in
a split. Update the training configuration's `dataset` and `output` paths.
Existing datasets are not overwritten. Use `--help` on each preparation script
for config/output overrides.

## Training configurations

| Configuration | Trainable components | Early stopping |
|---|---|---|
| `joint_full_mlp.json` | Q/V LoRA + full trajectory MLP + full scoring MLP | Disabled; 20 epochs |
| `joint_adaptation.json` | Q/V LoRA + final trajectory layer + full scoring MLP | Patience 5 |
| `score_head.json` | Scoring MLP, soft-error CE | Patience 5 |
| `score_head_hard_best.json` | Scoring MLP, hard-best CE | Patience 5 |

Configurations live in `config/training/`. Joint runs use
`scripts/train_joint_simpl.py`; scoring-only runs use
`scripts/train_original_simpl.py`. Current configurations use six seconds for
loss targets, evaluation, and checkpoint selection. Archived runs retain their
original settings.

Joint loss is equally weighted hard-best cross-entropy and winner-only Smooth L1.
The target mode minimizes `0.5 * ADE + 0.5 * FDE` over six seconds. Optional
trajectory preservation is disabled in the supplied configurations. Unlisted
weights remain frozen.

Validation metrics are unweighted averages over eligible actor windows with
complete targets. Training weights affect losses, not reported trajectory metrics.
Checkpoint selection compares six-second top-1 `(miss_rate, mean_fde_m,
mean_ade_m)` in that order. The 2 m miss threshold is a validation criterion,
not a term in the training loss.

## Scoring-only alternative

```bash
.venv-original/bin/python scripts/train_original_simpl.py \
  --config config/training/score_head_hard_best.json --device cuda

.venv-original/bin/python scripts/evaluate_original_checkpoint.py \
  --config config/training/score_head_hard_best.json \
  --checkpoint training_runs/original_score_head_hard_best_6s_v1/best.pt \
  --split val --device cuda --output reports/scoring_validation.json
```

Omit `--checkpoint` to evaluate the pretrained baseline. For joint LoRA weights,
use `evaluate_joint_checkpoint.py` instead.

## Checkpoints and resume

`best.pt` retains the best validation model, including epoch 0 if the pretrained
baseline wins. `last.pt` saves the latest state for exact epoch-boundary resume.
Both are saved after every epoch with SHA-256 sidecars. Disabling early stopping
with `early_stopping_patience: null` is supported by the joint runner and does
not disable best-model selection or learning-rate scheduling.

Resume using `--resume /path/to/last.pt`; omit `--config` on joint resume to
restore the saved configuration. Use a new output directory for a new experiment.
Initializing a new dataset from a fine-tuned checkpoint is a separate workflow
and is not currently exposed by the launcher.

## Left-turn collection

`datasets/left_turn_scenes_v1` is separate from the manual-driving corpus.
November 21: 5 training bags, 166 scenes, 989 actor windows. November 5: 2
validation bags, 98 scenes, 711 actor windows. Dates stay together; no separate
final-test split is assigned. The traffic-lights-only clip lacks tracking and
is excluded. All targets use six seconds; individual actors are not automatically
labelled as turning based on the bag name.

Reproduce preparation with `config/training/left_turn_inventory.json`,
`left_turn_reader.json`, `left_turn_splits.json`, and `left_turn_scenes.json`.
Use `inventory_artemis_bags.py --config ...`, then `audit_manual_bag_reader.py
--config ...`, then `prepare_manual_scenes.py --config ...`. The reader verifies
missing embedded schemas using exact installed RIHS hashes or an explicitly
configured same-hash schema reference; it never guesses an incompatible layout.

Training configuration: `config/training/left_turn_joint_full_mlp.json` (fresh
pretrained initialization; no training was started during preparation).
To evaluate an existing joint checkpoint on this dataset:

```bash
.venv-original/bin/python scripts/evaluate_joint_checkpoint.py \
  --checkpoint training_runs/original_joint_lora_r4_full_mlp_6s_v1/best.pt \
  --dataset datasets/left_turn_scenes_v1 --split val --device cuda \
  --output reports/left_turn_finetuned_validation.json
```

Preparation results: `reports/left_turn_dataset_summary.md`.

## Optional direct top-1 loss

```bash
.venv-original/bin/python scripts/train_joint_simpl.py \
  --config config/training/joint_full_mlp_top1.json --device cuda
```

This is a fresh full-manual-dataset run with Q/V LoRA and both full MLPs.
It uses `1.0 * hard-best CE + 0.25 * best-path Smooth L1 + 1.0 * top1 error`,
where `top1 error = 0.5 * ADE + 0.5 * FDE` of the highest-logit mode over six
seconds. Argmax is detached: regression updates that selected path; CE trains
mode scoring. No probability-averaged trajectory is formed.

The optional `loss.top1` block controls `enabled`, `coefficient`, `ade_weight`,
`fde_weight`, and `horizon_s`; selection is detached and complete targets are
required. Omit it for the previous loss, or disable it with coefficient zero.
The new config selects checkpoints by top-1 ADE, then FDE, then miss rate;
the scheduler monitors ADE. All 20 epochs run with early stopping disabled.
Logs and checkpoint reports include the separate `top1` loss component.
Output: `training_runs/original_joint_lora_r4_full_mlp_top1_6s_v1`.
The supplied coefficients are experimental starting values, not tuned results.
