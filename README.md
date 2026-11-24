# Prediction Lab

Offline motion prediction evaluation and Artemis tracking-data fine-tuning.
The canonical checkout is `/home/kyle/aUToronto/prediction_lab`. The former
`/home/kyle/aUToronto/prediction_benchmark` path remains a compatibility symlink
for existing ROS launch defaults, virtual-environment entry points, build
caches and archived experiment paths. Existing commands below still work.

The Python `benchmark` package and its public interfaces retain their names.
The internal CMake project name also stays unchanged for build provenance.
Artemis remains an external source dependency; datasets and model weights are
not committed here. The GitHub remote is unchanged by the local rename.

## Artemis fine-tuning foundation

Step 1 adds recursive bag inventory, collection-date grouping, schema checks,
source fingerprints, and preliminary tracking/window statistics. Step 2 adds
a causal offline reader for the three manual-driving bags and a model-free
audit against the production ROS callbacks and preprocessing tensors. Step 3
builds compressed supervised scenes, masked future targets, quality diagnostics
and explicit session-split manifests. Step 4 adds a gradient-enabled original
model adapter, actor-local targets and variable-size batching. Step 5 adds
scoring-head training, weighted ranking losses, top-1 validation, checkpointing
and resume. Normal training requires reviewed split assignments; the initial
three-bag corpus supports explicitly marked development smoke runs only.

The expanded October 28 corpus uses a separate same-drive chronological
train/validation configuration: bags 0-11 train, bag 12 excluded as a temporal
buffer, and bags 13-15 plus 28 validate. Use
`config/training/score_head_expanded.json` after preparing that dataset. See the
[expanded-corpus commands](training/README.md#expanded-october-28-corpus).

See [training/README.md](training/README.md) for commands, limitations and the
remaining milestones. Configuration lives in
`config/training/artemis_inventory.json`; the generated first-pass inventory is
`reports/training_inventory/inventory.json` with a readable `.txt` companion.
Manual-reader audit results are written to `reports/manual_reader/summary.json`.
The initial scene corpus is `datasets/manual_scenes_v1/manifest.json`. It contains
464 scenes and 5,400 supervised actor windows; the current three-bag collection
remains unassigned pending session review and an independent validation split.
Adapter parity and gradient-audit results are in
`reports/original_training_adapter/validation.json`.

Active original-model checkpoint paths are project-relative. Archived run
manifests and results are preserved unchanged. The compatibility symlink keeps
the existing environments usable without reinstalling packages or rewriting
historical experiments. Do not remove it until those external callers and
environment entry points have been migrated.

## Original versus Autoware SIMPL videos

Compare both SIMPL checkpoints at six seconds using the native original-model
run, which preserves the baseline Autoware forecasts. All committed scenario
artifacts are hash-checked before scoring. This reuses saved inference outputs:

```bash
cd /home/kyle/aUToronto/prediction_benchmark
.venv-original/bin/python scripts/compare_simpl_models.py \
  runs/original_av2_native_1000 \
  --output-dir results/autoware_vs_original_6s_1000
```

Use a new output directory for each invocation. Outputs include paired metrics,
a JSON comparison report, five diagnostic MP4 examples, PNG previews, and an
`index.html` gallery. Each panel displays all six probability-ranked modes,
including low-confidence modes, with shared map bounds and separate legends.
Videos animate a fixed forecast at half speed; they do not rerun inference.
Selection uses future labels, requires moving vehicles with at least 15 m net
future displacement, and includes a sustained turn, alternate-mode recovery,
each model's largest top-1 advantage, and straight driving. These examples are
diagnostic, rather than an unbiased visual sample. Original SIMPL uses its native
50-state observation window (48 encoder slots); Autoware uses eight states.

This directory contains local benchmark tools and experiment records. Artemis is
an external source dependency at the path in config/experiment.json. All new
benchmark development and generated outputs belong here.

## Step 1 completed

- Found 24,988 scenario Parquet files in the supplied validation directory.
- Verified a corresponding map JSON exists for each discovered scenario.
- Deep-inspected 32 scenarios selected deterministically by seeded SHA-256 ordering.
  Every sampled scenario has 50 observed steps (0–49), 60 future steps (50–109),
  and a complete focal track. This is a sampled schema/content check.
- Checked the ONNX graph with onnx.checker and verified all tensor names,
  shapes, and float32 types against the current Artemis implementation.
- Recorded checkpoint and predictor source hashes, Git revision and local changes,
  current ROS configuration, environment versions, dataset inventory hash,
  sampled Parquet hashes, and deterministic scenario selection.
- Selected an initial set of 1,000 scenarios and a 32-scenario pilot.

The pilot contains 29 vehicle, 1 pedestrian, and 2 bus focal targets.
The full dataset has been inventoried; only the 32 pilot Parquet files were
deep-inspected. Future adapters must validate each scenario as it is loaded.

## Verified checkpoint

Path: /home/kyle/aUToronto/autoware_data/ml_models/simpl_prediction/simpl.onnx

SHA-256: ad5e03983193c4d188432f314334697d6a216e7ffc91fb651eee5d6e4c42f492

| Tensor | Shape | Type |
| --- | --- | --- |
| actor | 50 × 12 × 8 | float32 |
| lane | 300 × 10 × 4 | float32 |
| rpe | 350 × 350 × 5 | float32 |
| pred_scores | 50 × 6 | float32 |
| pred_trajs | 50 × 6 × 80 × 4 | float32 |

The local model documentation identifies Autoware artifact simpl/v0.1.0.
It explicitly states that training data and training configuration are
undocumented. The ONNX graph contains no metadata identifying them.
Treat this as a transfer evaluation; training/validation overlap is unknown.

Artemis pushes one state per tracking callback into its 8-state history queue,
without temporal resampling. The benchmark proposes the most recent eight AV2
states at 10 Hz (0.7 seconds between oldest and newest states), with masks for
missing observations. Training-time history cadence is unverified. The 0.1 s
output cadence is established by Artemis's postprocessor, rather than by tensor
dimensions alone. Review these assumptions before interpreting benchmark errors
as performance under the model's training protocol.

## Experiment definition

config/experiment.json is the authoritative local protocol.

- Use the supplied AV2 validation split and one forecast per focal track/scenario.
- Supply only observed steps 0–49 to predictors. Score steps 50–109.
- Use all compatible observed actors as context, subject to SIMPL capacity limits.
- Keep the focal target-selection policy separate from neighbor/context selection.
- Compare both predictors at 1, 3, 5, and 6 seconds on the 0.1 s grid.
- Run centerline through 6 seconds, warming its filter with observed history.
- Retain all six SIMPL modes, crop its 80 future steps to the first 60, use dataset
  headings, and disable stationary overrides for the primary experiment.
- Report all focal targets and a moving-vehicle subset using at least 1 m net
  displacement in the preceding second of observations.
- Report ADE, FDE, endpoint miss rate (>2 m), top-K recovery, coverage, similarity,
  and runtime. Independently minimized ADE/FDE are custom comparison metrics.
- Reset predictor state per scenario and report unsupported/omitted targets.
- AV2 VEHICLE combines cars and trucks; BUS maps to LARGE_VEHICLE.
- Only observed states can determine motion subsets or input selection.

## Reproduce the inspection

Run in Ubuntu:

```bash
cd /home/kyle/aUToronto/prediction_benchmark
.venv/bin/python scripts/inspect_inputs.py
```

To recreate its inspection environment:

```bash
python3 -m venv .venv
.venv/bin/pip install --no-deps -r requirements-lock.txt
.venv/bin/python scripts/inspect_inputs.py
```

Reports are refreshed on each inspection. Preserve a copy with each future run.

- reports/preflight.json contains inspection results and source fingerprints.
- reports/scenario_selection.json contains the full deterministic order, pilot,
  and initial subset.
- requirements-lock.txt records the installed inspection dependencies.

This step audits data and defines the experiment. Predictor adapters, inference,
accuracy scoring, and visualization are subsequent milestones. Review the
open_questions in the configuration during those milestones.

## Sources

- Local checkpoint README and deploy_metadata.yaml beside simpl.onnx.
- Artemis prediction sources referenced and hashed in reports/preflight.json.
- AV2 schema and target categories:
  https://argoverse.github.io/user-guide/datasets/motion_forecasting.html

## Step 2 completed

The benchmark now has a shared scenario representation and an offline runner:

- benchmark/scenario.py defines observed actor histories, availability masks,
  deterministic numeric IDs, ego/focal identifiers, map geometry, and a separate
  future-reference record.
- benchmark/av2_reader.py reads Parquet and map JSON files. It builds predictor
  inputs strictly from observed rows. Coordinates stay in each scenario's map
  frame, velocities remain in that frame, and heading is in radians. Raw map
  geometry retains lane boundaries, centerlines, connectivity, and crossings for
  the next adapter step.
- benchmark/runner.py loads scenarios in the audited deterministic order and
  writes one completed artifact directory per scenario. Each directory is
  committed atomically after preparation and any requested predictors succeed.
- The runner checks the configuration, checkpoint, and audited Artemis source
  hashes before running. A run manifest freezes those inputs, selected scenario
  files, runner source hashes, and any executable hashes.
- Repeating a command resumes its completed scenarios after checking artifact
  hashes. Changed inputs require a fresh run directory. An interrupted/failed
  scenario can be retried. A lock prevents concurrent writers to the same run.

The 32-scenario pilot was prepared in runs/pilot_adapted and successfully
resumed. No model adapters or real forecasts have been run at this stage.

### Prepare or resume scenarios

```bash
cd /home/kyle/aUToronto/prediction_benchmark

.venv/bin/python scripts/run_benchmark.py \
  --subset pilot \
  --run-dir runs/pilot_adapted
```

Use --subset initial for the selected 1,000 scenarios or --subset full for the
inventory. --limit N selects the first N scenarios of that subset. Use a separate
run directory for different subsets, limits, sources, or predictor settings.
The full preparation stores a copy of each scenario map in input.json, so begin
with the pilot when developing adapters.

Each scenario directory contains:

- input.json with observed actor histories and map geometry.
- reference.json with the focal future positions and moving-vehicle subset flag.
- completion.json with artifact hashes and preparation/prediction status.

run_manifest.json identifies the full run. Times are relative to the forecast
cutoff: observed times range from -4.9 to 0 seconds, reference times from 0.1 to
6 seconds. Missing observed states are JSON null with availability=false.
Neither dimensions nor unmeasured z coordinates are invented in this layer.

The motion subset is derived from the observed focal history. A vehicle or bus
must have complete history over the preceding second and move at least 1 m.
Vehicle and bus remain separate object types in the records. Non-target actors
are retained for context even when absent at the cutoff, with explicit flags.

### Predictor executable contract for subsequent adapters

A future C++ adapter can be passed using:

```bash
.venv/bin/python scripts/run_benchmark.py \
  --subset pilot --run-dir runs/pilot_predictions \
  --predictor centerline=/absolute/path/to/centerline_adapter \
  --predictor simpl=/absolute/path/to/simpl_adapter
```

These adapter executables are implemented in subsequent milestones. Each receives
one JSON document on stdin with schema_version, scenario, adapted, and parameters.
scenario uses the input.json schema. parameters contains the configured SIMPL
and centerline settings and model_path. Future labels and dataset paths are not
sent to the predictor. Each invocation starts a fresh process in a temporary
working directory, so per-scenario state is reset. This is an API boundary; it
does not sandbox arbitrary executables from the host filesystem.

An adapter emits one JSON document to stdout, with logs on stderr:

```json
{
  "scenario_id": "<input scenario ID>",
  "target_track_id": "<input focal track ID>",
  "frame_id": "scenario_map",
  "dt_s": 0.1,
  "start_offset_s": 0.1,
  "modes": [
    {"probability": 1.0, "xy_m": ["60 finite [x,y] points"]}
  ]
}
```

The xy_m entry above describes the array length. Actual responses must contain
60 numeric coordinate pairs. The runner validates IDs, coordinates, mode
probabilities, and the temporal grid and stores prediction_NAME.json with the
output, adapter stderr, and process wall latency. This latency includes process
startup. Dedicated inference timings belong to the later benchmark stage.

If an adapter fails or times out, the runner exits and leaves the scenario
uncommitted. Earlier completed scenarios remain resumable.

### Verification

```bash
.venv/bin/python -m unittest discover -s tests -v
```

Checks cover future-label isolation, missing-state masks, identity mapping,
resuming completed artifacts, detecting modified outputs, retrying after
prediction failure, and prediction time/coordinate validation.


## Step 3 completed

benchmark/adapters.py converts ScenarioInput into the observed inputs consumed
by the later predictor wrappers. Prepared scenarios now also contain
adapted_input.json and centerline_map.yaml. The YAML uses Artemis LaneMap's
existing lanes/id/points/successors format.

### Actor conversion

- Map XY positions, heading radians, and map-frame XY velocities are preserved.
  The existing C++ preprocessing will perform its usual local-frame transforms.
- VEHICLE maps to the SIMPL VEHICLE label and centerline classification car.
  BUS maps to LARGE_VEHICLE and bus; pedestrian, motorcyclist, and cyclist map
  to their corresponding existing predictor classes.
- Unsupported SIMPL classes and actors absent at the forecast cutoff are
  excluded with diagnostic counts.
- SIMPL receives the latest eight observed grid slots, with invalid slots
  represented by is_valid=false and zero placeholders. Histories spanning gaps
  retain explicit masks. This grid policy differs from ROS callback history
  reset behavior on disappearance and is recorded in experiment.json.
- Eligible actors are selected by distance to observed ego, capped at the
  source configuration's 50 actors. Equal-distance ties use deterministic
  numeric IDs. The target is never forcibly inserted; its target_status
  reports capacity or class exclusions.
- Centerline receives all 50 observed frames chronologically, including
  non-target actors, with preserved numeric IDs, pose/quaternion, speed,
  velocity, and classification. The wrapper can initialize the existing
  motion filter from these frames before making the cutoff forecast.
- Centerline timestamps start at a synthetic positive origin of 1 s, preserving
  0.1 s intervals. Its filter treats nonpositive timestamps as missing, so the
  negative relative observation times are retained separately for reporting.
- AV2 motion forecasting provides no actor height or dimensions. z=0 and
  size=[0,0,0] are explicit placeholders for fields unused by these algorithms.
  Those values do not represent measured object sizes.

### Map conversion

- VEHICLE and BUS centerlines and their available successor IDs are exported
  for centerline prediction. Bike-only lanes are excluded from vehicle routing.
  Successor references outside the retained crop/type set are removed and counted.
- If a centerline is absent, it is derived from equally sampled left/right
  boundaries. Degenerate geometry is reported and skipped.
- SIMPL receives lane centerlines, lane markings/boundaries, and crossing
  polygons. Boundary colors are omitted from the MapLabel mapping, while
  solid/dashed combinations and lane types receive the corresponding enum IDs.
- Polylines use 20 equal-distance XY samples, matching Artemis's map converter.
  Map XYZ values are preserved. Identical boundary geometry with the same label
  is deduplicated, including reversed vertex order.
- Crossing edge directions are aligned before constructing the open perimeter,
  preventing reversed source edges from producing a self-crossing polygon.
- Lane polygons/drivable areas remain in input.json. The current model-facing
  adapter exports the polylines used by existing preprocessing. Semantic labels
  are retained in adapted metadata; the current four-channel lane tensor uses
  geometry features.
- SIMPL polyline distance filtering, splitting into 10-point chunks, selecting
  300 chunks, and tensor construction remain the existing C++ preprocessor's job.

### Prepare and verify adapted data

```bash
cd /home/kyle/aUToronto/prediction_benchmark

.venv/bin/python scripts/run_benchmark.py \
  --subset pilot --run-dir runs/pilot_adapted

.venv/bin/python scripts/validate_adapters.py runs/pilot_adapted \
  --output reports/adapter_validation.json

.venv/bin/python -m unittest discover -s tests -v
```

The runner's predictor stdin payload now includes adapted alongside scenario
and parameters. Each adapter consumes the corresponding simpl or centerline
section of adapted. The same data is written to adapted_input.json for
inspection, and the lane YAML is available for LaneMap.loadFromYaml.

All 32 pilot scenarios were converted and artifact-validated. All 32 focal
targets survived SIMPL selection. Totals were 1,725 centerline lanes, 4,962
SIMPL polylines, and 749 selected actor histories across the scenarios.
Twelve regression tests pass, including topology filtering, map resampling,
crossing orientation, labels, actor masks, coordinate preservation, target
capacity exclusion, and future-label isolation.

Older preparation directories have earlier run signatures and remain historical.
After adapter source/configuration changes, use a fresh run directory.
Actual C++ predictor invocation and tensor-level adapter verification belong
to step 4.

## Step 4 completed

The standalone C++ wrappers compile the existing Artemis predictor source files
through ARTEMIS_SOURCE. CMake outputs remain in this directory's build folder.

- cpp/centerline_adapter.cpp loads the exported map through LaneMap.loadFromYaml,
  warms VehicleMotionFilter with chronological observed states, associates the
  focal track, and invokes CenterlinePredictor or the existing CV fallback.
  Diagnostics distinguish a spline forecast, stationary/non-vehicle fallback,
  missing lane association, and an internal spline feasibility fallback.
- cpp/simpl_adapter.cpp constructs AgentHistory and Polyline objects, invokes
  the existing PreProcessor, CUDA OnnxRuntimeEngine, and PostProcessor, and
  returns the focal track's six modes at score threshold zero.
- Both wrappers omit the current-state sample. Each output contains 60 future
  points at offsets 0.1 through 6.0 s.
- The runner records explicit excluded statuses for unsupported/capacity-limited
  SIMPL targets, rather than treating them as successful forecasts.
- build/predictor_build.json records wrapper and Artemis source hashes,
  executable hashes, and the ONNX Runtime library hash. The runner validates
  those fingerprints before using locally built wrappers.
- ONNX Runtime initially resolved a Linux CUDA driver unable to access the WSL
  GPU. config/experiment.json now explicitly prioritizes /usr/lib/wsl/lib and
  /opt/onnxruntime-gpu/lib in child-process LD_LIBRARY_PATH. This setting is
  recorded in each run manifest.

### Build and run

```bash
cd /home/kyle/aUToronto/prediction_benchmark
source /opt/ros/jazzy/setup.bash
source /home/kyle/aUToronto/artemis_ws/install/setup.bash

.venv/bin/python scripts/build_predictors.py

.venv/bin/python scripts/run_benchmark.py \
  --subset pilot --run-dir runs/pilot_predictions \
  --predictor centerline="$PWD/build/centerline_adapter" \
  --predictor simpl="$PWD/build/simpl_adapter"
```

The completed pilot can be resumed with that command. For another subset or
changed source/configuration, choose a fresh run directory. Refresh the input
audit with scripts/inspect_inputs.py and rebuild if source/configuration checks
identify a change.

Each scenario now contains prediction_centerline.json and prediction_simpl.json.
Each file stores the validated prediction, executable wall latency, and stderr.
The prediction contains per-stage timing and model/fallback diagnostics.

Both wrappers create new predictor state for every scenario. SIMPL creates a
new CUDA session and performs its first inference in each process. Its current
timings therefore include cold execution and are unsuitable for drawing
steady-state latency conclusions. Session setup, preprocessing, inference,
postprocessing, and total wrapper time are recorded separately.

### Pilot verification

```bash
.venv/bin/python scripts/validate_predictions.py runs/pilot_predictions \
  --output reports/pilot_prediction_checks.json --check-equivariance

.venv/bin/python -m unittest discover -s tests -v
```

Both models completed all 32 scenarios. Centerline used spline paths for 24,
stationary fallback for 4, internal CV fallback for 3, and non-vehicle CV for 1.
SIMPL returned six modes for every target, with the verified 50x12x8 actor and
300x10x4 lane tensors.

The verification checks the temporal grid, lengths, finite values,
probabilities, observed starting positions, and artifact integrity for every
pilot forecast. On the first scenario, rotating and translating the complete
adapted input yielded transformed centerline forecasts within numerical
precision and SIMPL forecasts within 0.001 m. Repeat runs matched exactly.

Fifteen regression/integration tests pass, including a straight-car trajectory
with known first and last future positions, stationary output, explicit
exclusions, target masking, and resumability. Accuracy scoring against AV2
annotations is step 5.


## Step 5 completed

benchmark/evaluation contains the offline scorer for frozen prediction runs.
It reads the existing run artifacts and future reference annotations. Scoring
does not invoke the predictors.

### Score the pilot

```bash
cd /home/kyle/aUToronto/prediction_benchmark

.venv/bin/python scripts/score_benchmark.py runs/pilot_predictions \
  --output-dir results/pilot --pairwise-details
```

Existing reports are replaced after the new scoring pass completes. Add
--similarity-thresholds-m to change the default 0.5, 1, and 2 m thresholds.
--bootstrap-samples defaults to 1000, with --seed 42. Zero bootstrap samples
disables confidence intervals. --pairwise-details is optional because its
per-scenario CSV can become large on the full split.

### Outputs and interpretation

- summary.csv groups by all/moving focal targets, object type, horizon, and
  model. The object_type=all rows aggregate targets without double-counting.
  Primary error columns use the same paired scenarios for both models.
  eligible, usable, paired, and coverage identify the scoring denominator.
  available_* columns also describe each model's own usable forecasts.
- forecast_metrics.csv provides per-target top-mode and independently minimized
  ADE/FDE, endpoint misses, availability/exclusion reasons, and pairing flags.
- mode_rank_details.csv and mode_rank_summary.csv report top-K errors, miss
  rates, marginal error reductions, first miss recoveries, cumulative recoveries,
  and recoveries by modes scoring below 15%. Summaries distinguish available
  SIMPL forecasts from the paired comparison cohort.
- mode_similarity_summary.csv compares every pair of SIMPL ranks at each
  horizon. Similar means maximum separation at all sampled times is at most
  the threshold. The optional mode_pair_details.csv includes endpoint, mean,
  and maximum separation for each forecast.
- paired_comparison.csv reports SIMPL minus centerline for top-mode ADE, FDE,
  and miss rate. Negative values favor SIMPL. The percentile 95% intervals
  resample focal scenarios with replacement. There is one focal target per
  scenario, so each scenario is one resampling unit. Single-scenario groups
  have blank intervals.
- diagnostics.json records missing/excluded predictions, effective centerline
  methods and fallback reasons, and mean/median/p90 recorded stage/process
  latency. Existing timing data reflects cold process/session execution.
- scoring_manifest.json records input and output hashes, scoring source hashes,
  metric conventions, package versions, official metric module hash, and
  bootstrap/similarity settings.

A scoring pass verifies every committed artifact hash. Incomplete scenarios
remain in eligible coverage counts, using their audited source annotations to
determine class/subset membership. Missing/excluded predictions are not
assigned fabricated displacement errors. Corrupt committed artifacts cause
a scoring error.

Forecasts and annotations are compared at the configured 0.1 s grid through
1, 3, 5, and 6 s, excluding the cutoff state. A miss is FDE strictly greater than
2 m. Independent minADE and minFDE may select different modes. Probability
sorting is descending, preserving original order on ties. Fewer than K
published modes carry the last available best error forward.

The moving subset uses the existing observed-history rule: vehicle or bus,
complete preceding 1 s of history, and at least 1 m net displacement. This
subset does not inspect future displacement.

### Official metric checks and verification

AV2's compute_ade, compute_fde, and compute_is_missed_prediction functions are
called to cross-check every scored per-mode array. This environment installs
the AV2 package for its metric utilities with --no-deps, plus the dependencies
needed by those utilities. The lock file captures this metric-focused environment.
Recreate it with:

```bash
python3 -m venv .venv
.venv/bin/pip install --no-deps -r requirements-lock.txt
```

This setup supports the benchmark's own Parquet/map reader and AV2 metric
utilities. AV2 sensor, visualization, and training modules have additional
dependencies.

Twenty unit/integration tests pass. The scorer tests specifically check
independent ADE/FDE minima, the strict miss threshold, whole-path similarity,
rank sorting/recovery, fixed denominators when modes are missing, subset
selection, missing/excluded forecasts, bootstrap behavior, and artifact
integrity.

### Pilot results

All 32 focal scenarios were paired; 24 qualify for the moving-vehicle subset.
The scoring pass completed 256 official per-mode metric checks. At 6 s:

| Population | Model | Mean ADE | Mean FDE | Top-mode miss rate |
| --- | --- | --- | --- | --- |
| All 32 focal targets | Centerline | 4.31 m | 11.33 m | 90.6% |
| All 32 focal targets | SIMPL | 2.76 m | 7.77 m | 84.4% |
| 24 moving vehicle targets | Centerline | 4.37 m | 11.22 m | 95.8% |
| 24 moving vehicle targets | SIMPL | 2.61 m | 7.62 m | 91.7% |

Across all focal targets, retaining all six SIMPL modes reduces 6 s misses
from 27 to 14 and mean minFDE to 4.67 m. In the moving subset, misses fall
from 22 to 10 and mean minFDE to 4.15 m.

These pilot results are pipeline validation on a small subset. Checkpoint
training data, overlap, and temporal assumptions remain documented uncertainties.
The score conventions are a custom comparison, rather than a claim of official
leaderboard equivalence.

## Step 6 completed

scripts/render_benchmark.py renders the saved prediction artifacts into PNG
figures and a local HTML gallery. It does not rerun inference. Artifact hashes
are checked before reading predictions.

Each figure shows the local lane map/crossings, nearby observed actors, ego,
the focal observed history, the annotated future, the centerline forecast,
and all available SIMPL modes. Each SIMPL probability rank has a consistent
color in the spatial plot, time-error plot, and score/ADE/FDE table.
Legends and the metric table are outside the trajectory panel. Bounds include
the entire focal history, future, and all predictions, with equal map-axis scale.

### Render the representative pilot examples

```bash
cd /home/kyle/aUToronto/prediction_benchmark

.venv/bin/python scripts/render_benchmark.py runs/pilot_predictions \
  --output-dir results/pilot/visualizations
```

Open results/pilot/visualizations/index.html in a browser. Click a figure for
full resolution. selection.json records the selected scenario IDs, reasons,
future displacement, turn angle, recovery rank, errors, and image hashes.

The automatic selection covers straight driving, turning, a stationary target,
slowing to a stop, pedestrians, a top-1 miss recovered by another SIMPL mode,
centerline CV fallback, cases favoring either model, and large errors.
A unique scenario is preferred for each category. Absent categories are
explicitly reported. These are diagnostic selections using annotated futures
and errors; they do not represent aggregate performance or change predictor
inputs.

The 32-scenario pilot yielded ten distinct examples and covered every category.
Examples include:

- Vehicle 95658, scenario 73633422-e4b9-47fb-88c3-8b2441665284:
  future displacement 31.6 m; SIMPL top-mode FDE 10.61 m, centerline FDE
  7.86 m, and rank-5 SIMPL FDE 1.65 m at a score of approximately 0.3%.
- Vehicle 26617, scenario 8f36c7b4-17ec-4497-8452-3e35597ce002:
  future displacement 65.7 m with an internal centerline CV fallback.
- Vehicle 30692, scenario 3dff39d5-e98a-478c-b077-7d9912fce88c:
  slowing to a stop; centerline FDE 23.69 m versus SIMPL top-mode 2.92 m.
- Vehicle 69204, scenario 9c0127f5-8646-4665-bf4d-f6f410cca9c6:
  turning; centerline FDE 18.54 m versus SIMPL top-mode 7.62 m and
  best-mode FDE 1.71 m.

These examples identify behaviors for review. The plots alone do not establish
the cause of a prediction error.

### Render a selected scenario or every completed scenario

```bash
.venv/bin/python scripts/render_benchmark.py runs/pilot_predictions \
  --scenario-id 73633422-e4b9-47fb-88c3-8b2441665284 \
  --horizon-s 5 \
  --output-dir results/pilot/selected_5s

.venv/bin/python scripts/render_benchmark.py runs/pilot_predictions \
  --all --output-dir results/pilot/all_visualizations
```

Repeat --scenario-id to select several scenarios. --horizon-s defaults to 6
and must match a future sample on the configured grid. --dpi defaults to 150.
Figures/gallery files are refreshed when rerun.

All ten pilot figures were visually inspected. Twenty-four tests pass,
including deterministic selection, explicit absent categories, correct horizon
selection, all six mode traces/table rows, and a legend outside the spatial plot.

## Configurable SIMPL history spacing

Use --history-dt-s on the runner to change the interval between SIMPL's eight
history states. The default remains simpl.history_dt_s from experiment.json
(0.1 s). The CLI override is saved in the effective run configuration; it
does not require changing or refreshing the base configuration audit.

| Spacing | Oldest-to-newest span | Selected AV2 timesteps |
| --- | --- | --- |
| 0.1 s | 0.7 s | 42, 43, 44, 45, 46, 47, 48, 49 |
| 0.2 s | 1.4 s | 35, 37, 39, 41, 43, 45, 47, 49 |
| 0.5 s | 3.5 s | 14, 19, 24, 29, 34, 39, 44, 49 |
| 0.7 s | 4.9 s | 0, 7, 14, 21, 28, 35, 42, 49 |

Spacing must be a positive multiple of AV2's 0.1 s observation grid. The eight
samples must fit in the observed window, so 0.7 s is the maximum for this
configuration. Missing samples remain masked at their selected timesteps.
The adapter subsamples the observed data without interpolating or filling
missing states from later observations.

The cutoff stays at timestep 49. Actor selection, the current ego state, the map,
the centerline warmup, the motion subset, and the future scoring grid continue
to use the same inputs. Changing history spacing changes displacement features
but preserves the measured velocities and headings at the selected states.
The checkpoint's intended training cadence remains undocumented.

### Run a 0.5 s experiment on the same 1,000 scenarios

```bash
cd /home/kyle/aUToronto/prediction_benchmark
source /opt/ros/jazzy/setup.bash
source /home/kyle/aUToronto/artemis_ws/install/setup.bash

.venv/bin/python scripts/run_benchmark.py \
  --subset initial --history-dt-s 0.5 \
  --run-dir runs/initial_1000_history_05 \
  --predictor centerline="$PWD/build/centerline_adapter" \
  --predictor simpl="$PWD/build/simpl_adapter"

.venv/bin/python scripts/score_benchmark.py \
  runs/initial_1000_history_05 --output-dir results/initial_1000_history_05
```

Use a fresh run directory for each spacing. Repeating the same command resumes
that spacing's run. No C++ rebuild is needed. These controls apply to the
standalone AV2 benchmark.

adapted_input.json records simpl.history_sampling, including spacing, span,
selected timestep indices, and relative timestamps. scripts/validate_adapters.py
uses the run's configured spacing to verify the selected actor samples and can
also validate older 0.1 s artifacts without this metadata.

Twenty-nine tests pass, covering index selection, invalid spacing, default
behavior, missing-state masks, cutoff anchoring, and unchanged comparison
inputs. An actual GPU smoke run at 0.5 s returned six valid 6 s SIMPL modes;
its centerline forecast matched the original pilot forecast exactly. The run
is stored in runs/history_spacing_05_smoke and its checks are recorded in
reports/history_spacing_05_checks.json.

## Offline side-by-side comparison videos

`scripts/render_comparison_video.py` exports synchronized SIMPL and centerline
MP4 panels from the saved benchmark artifacts. It does not rerun either model
or use ROS/RViz. It checks the completed artifacts using the same signature and
hash validation as the static renderer. The required encoder is `ffmpeg` with
`libx264` on PATH (Ubuntu: `sudo apt install ffmpeg`).

Render up to three automatically selected moving-vehicle examples with at least
10 m future displacement:

```bash
cd /home/kyle/aUToronto/prediction_benchmark

.venv/bin/python scripts/render_comparison_video.py \
  runs/initial_1000_predictions \
  --moving-only --min-displacement-m 10 --limit 3 \
  --output-dir results/initial_1000/comparison_videos
```

Choose a particular scenario (repeat `--scenario-id` for several):

```bash
.venv/bin/python scripts/render_comparison_video.py \
  runs/pilot_predictions \
  --scenario-id 73633422-e4b9-47fb-88c3-8b2441665284 \
  --horizon-s 6 --fps 20 --speed 0.5 \
  --output-dir results/pilot/selected_videos
```

Each scenario produces `<scenario-id>.mp4`. Open `index.html` in the output
directory to play the videos. `video_manifest.json` records run identity, render
options, selected/skipped cases, video hashes, frame counts, and metrics.

Options:

- `--simpl-modes all` (default) shows all probability-ranked SIMPL modes;
  `--simpl-modes top1` shows only the highest-probability mode. No ground-truth
  oracle mode is selected for display. The labeled minADE/minFDE metrics still
  describe all saved SIMPL modes and are minimized independently.
- `--speed 1` is real-time playback; `0.5` is half speed; `2` is double speed.
- `--horizon-s` defaults to 6 and must be a supported forecast-grid endpoint.
- `--fps` defaults to 20. Display positions interpolate linearly between saved
  waypoints. This does not change scored forecasts or metrics.
- `--hold-s` defaults to 1 second at the endpoint.
- `--dpi 100` (default) produces 1600x900 video; 80 produces 1280x720.
- `--all` renders every eligible completed scenario; without `--all` or explicit
  IDs, automatic category selection matches the diagnostic static renderer.
  `--limit` caps the selected videos. Motion/displacement filters apply first.
- `--overwrite` permits replacing generated outputs; otherwise existing outputs
  are protected. MP4 encoding uses a temporary file before replacing its target.

The panels share fixed bounds, map orientation, scale, annotated future, and
observed history. Colored markers advance along the model forecasts while a black
marker follows the annotated future. Top-1 position error updates with playback;
ADE/FDE describe the entire selected horizon. Legends and metrics sit outside
the map panels. The centerline method/fallback reason is shown when available.

These runs contain **one forecast per scenario**, made at the observation cutoff.
The video animates this frozen forecast; predictions are not recomputed as the
future unfolds. Other actors are gray and frozen at the cutoff. Only the focal
actor has its annotated future animated. Data and inference configuration come
from the selected saved run, including its original history-spacing settings;
changing Artemis ROS launch flags does not change these saved AV2 forecasts.
Automatic selections use future labels/errors for diagnosis and are not an
unbiased sample for aggregate performance claims.

## Original SIMPL AV2 checkpoint (PyTorch)

The original HKUST model runs in this standalone benchmark, with no Artemis ROS
package changes. Source is pinned at commit
`2a33314c92f42feee2b1b1b863f394672cd23eca`; the upstream evaluation script's
`saved_models/simpl_av2_bezier_ckpt-fix.tar` is used (SHA-256
`689f1e7c71129a9745b17dba998baf91120b578fe749cd413bf6564f6c911337`).

`benchmark/original_simpl.py` reuses the upstream AV2 preprocessor, dataset
loader/collation, architecture, and strict checkpoint loading. It receives only
observed canonical records, never future annotations or a dataset path. Native
inputs use 50 observations at 10 Hz; the upstream loader discards the first two
encoder entries, giving actor tensors `N x 14 x 48` (4.7 s between the retained
endpoints), lane tensors `M x 10 x 16`, and six 60-step forecasts. Predictions are
converted back to scenario-map coordinates and sorted by probability.

### Environment

The existing `.venv` is unchanged. For a fresh installation:

```bash
cd /home/kyle/aUToronto/prediction_benchmark
mkdir -p external
git clone https://github.com/HKUST-Aerial-Robotics/SIMPL.git external/SIMPL
git -C external/SIMPL checkout --detach 2a33314c92f42feee2b1b1b863f394672cd23eca
python3 -m venv .venv-original
.venv-original/bin/python -m pip install \
  --extra-index-url https://download.pytorch.org/whl/cu124 \
  -r requirements-original-lock.txt
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
```

Paths and the checkpoint hash are in `config/original_model.json`; edit paths
if moving the benchmark. Upstream files are not edited. Three import-only
compatibility changes are applied in memory and recorded in provenance:
`fractions.gcd` becomes `math.gcd`, an unused `imp` import is removed, and the
upstream path-setup import is replaced by explicit adapter path setup.

Audit and validate:

```bash
.venv-original/bin/python scripts/inspect_original_model.py
.venv-original/bin/python scripts/validate_original_model.py
```

Reports: `reports/original_model_audit.json` and
`reports/original_adapter_validation.json`. Validation checks native feature and
prediction parity with genuine AV2 Parquet records, future-data isolation,
translation equivariance, checkpoint integrity, and artifact resume/tamper checks.

### Reuse the existing AV2 scenarios

The persistent runner reads the observed inputs and references of a completed
baseline run, validates its signed artifacts, then saves a separate run. It
loads the PyTorch checkpoint once; there is no cross-scenario tracking state.

```bash
.venv-original/bin/python scripts/run_original_benchmark.py \
  --base-run runs/pilot_predictions \
  --run-dir runs/original_av2_native_pilot

.venv-original/bin/python scripts/score_benchmark.py \
  runs/original_av2_native_pilot \
  --output-dir results/original_av2_native_pilot
```

The 32-scenario native-history pilot has been run. To evaluate the same existing
1,000-scenario baseline:

```bash
.venv-original/bin/python scripts/run_original_benchmark.py \
  --base-run runs/initial_1000_predictions \
  --run-dir runs/original_av2_native_1000

.venv-original/bin/python scripts/score_benchmark.py \
  runs/original_av2_native_1000 \
  --output-dir results/original_av2_native_1000
```

Use `--limit 1` for a smoke run in a separate directory, or `--device cpu` if
needed. Repeating the exact command resumes verified completed scenarios;
changed source, model, environment, or baseline artifacts require a new run.

For compatibility with existing scorers/renderers, `prediction_simpl.json` in
these **new original-model runs** contains the original checkpoint's forecast.
`prediction_simpl_autoware.json` preserves the baseline ONNX forecast separately;
it is not included in the standard two-model summary. Centerline forecasts are
copied unchanged from the baseline and carry their original timings. The native
variant is recorded in the run manifest and prediction diagnostics. Thus the
`model=simpl` rows in `results/original_av2_native_pilot/summary.csv` mean the
original model, while the same rows in the baseline summary mean Autoware SIMPL.

Existing static/video renderers accept the new run directories, for example:

```bash
.venv-original/bin/python scripts/render_benchmark.py \
  runs/original_av2_native_pilot \
  --scenario-id 9c0127f5-8646-4665-bf4d-f6f410cca9c6 \
  --output-dir results/original_av2_native_pilot/visualizations
```

`preprocess_ms` currently includes native map/feature conversion and temporary
feature-file I/O. `inference_ms` is synchronized GPU model execution, excluding
model loading and preprocessing; `first_inference` marks the cold call. This is
not a direct latency comparison with the baseline's per-process ONNX timings.
The executable `scripts/original_simpl_adapter.py` also supports the existing
JSON stdin/stdout predictor interface when `.venv-original/bin` is on PATH; the
persistent runner is preferred for repeated inference.

The original adapter now supports the controlled history windows described below.
ONNX export and Artemis bag input remain separate work. A comparison between the
original and Autoware checkpoints also includes feature, context-selection, and
weight differences; the within-checkpoint ablations isolate temporal input availability.

### Shared upstream predictor adapter interface (step 2)

`benchmark/predictors.py` provides `create_predictor(name)` with three explicit
names: `simpl_original`, `simpl_autoware`, and `centerline`. Each adapter accepts
an observed-only `ScenarioInput` or its canonical JSON representation and returns
the same forecast schema (scenario/target IDs, frame, 0.1 s offsets, ranked modes,
probabilities, positions, and timing diagnostics). `request_scenario()` also
accepts the existing runner's schema-version-1 request envelope. Supplied
`adapted` or `parameters` envelope fields are not used: features are rebuilt
from observations using the adapter's explicit configuration.

Run a single saved scenario through the original model:

```bash
cd /home/kyle/aUToronto/prediction_benchmark
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:/opt/onnxruntime-gpu/lib:${LD_LIBRARY_PATH:-}"

.venv-original/bin/python scripts/predict_scenario.py \
  --predictor simpl_original \
  --input runs/pilot_predictions/scenarios/9fcb3fe4-abe0-4732-8392-aa98005f5af2/input.json \
  --output results/original_adapter_example.json
```

Use `--predictor simpl_autoware` or `--predictor centerline` with the same input
to select the existing C++ adapters. They validate their compiled build/checkpoint
provenance and use the recorded preprocessing snapshot. They do not silently
rebuild from subsequently changed Artemis ROS sources. `--config` selects their
experiment configuration. `--model-config` selects settings for the original
checkpoint; `--device cpu` selects CPU execution for that checkpoint.

For repeated original-model inference, `--stream` accepts **one complete JSON
request per line** and emits one forecast per line. The checkpoint loads once
for the process. For example, with an observed-only JSONL request file:

```bash
.venv-original/bin/python scripts/predict_scenario.py \
  --predictor simpl_original --stream \
  --input observed_requests.jsonl --output predictions.jsonl
```

The original model uses `eval()` and inference mode; it has no cross-scenario
tracking state. The C++ adapters still run one subprocess per request, so their
session/startup timings differ. `--describe` prints model/build provenance.
Output files require `--overwrite` to replace; a failed request preserves an
existing output file. Standard-output streaming emits completed requests before
an error and then exits nonzero. Blank lines are ignored; empty input is rejected.

`scripts/original_simpl_adapter.py` remains compatible with the original runner's
stdin/stdout interface and also supports `--stream`. The persistent
`scripts/run_original_benchmark.py` remains the recommended batch evaluation
entry point and continues to use the same original feature/model implementation.
Existing run files and evaluation results are unchanged.

Regression checks:

```bash
.venv-original/bin/python -m unittest \
  tests.test_original_simpl tests.test_predictor_adapters -v
```

## Controlled history ablations (step 3)

`--history-steps` controls the original checkpoint's temporal input. Actor tensors
remain `N x 14 x 48`; weights, forecast cutoff, current state, native actor roster,
map, relative-position encoding, six output modes, and scoring labels stay fixed.
The option applies to all actors. Its default is the native control (`48`).

| `--history-steps` | Available input | Retained encoder time span |
| --- | --- | --- |
| `8` | Last 8 observed grid slots | 0.7 s |
| `16` | Last 16 observed grid slots | 1.5 s |
| `32` | Last 32 observed grid slots | 3.1 s |
| `48` | Native 50-observation preprocessing, producing 48 encoder slots | 4.7 s |

Values 1-47 are also supported. `48` is deliberately an exact native passthrough,
including the upstream boundary displacement from raw slot 1 into encoder slot 2.
It is not a separately masked 48-observation variant. Thus the native control
preserves the previously evaluated 50-observation model exactly.

For shorter windows, mask before upstream collation computes displacements:

- Set hidden heading, velocity, class, and validity features to zero.
- Repeat the first retained observed position through the hidden prefix, giving
  zero hidden displacements and zero displacement into the first retained slot.
- Refill missing positions/headings inside the retained window only from retained
  observations; never carry an older hidden observation across the boundary.
- Preserve existing missing-observation masks. Current velocity and heading remain
  the supplied estimates; the experiment does not rerun the upstream tracker.

Native full-history context selection is frozen before masking so actor selection
cannot change between variants. This tests temporal features conditional on that
fixed context, not whether hidden observations could have influenced context
selection. The original `input.json` remains intact for provenance, fixed motion
subset membership, and scoring. Effective window, padding policy, actor IDs, and
valid counts are recorded under `history_ablation` in predictions and manifests.

### Run the four-window comparison

```bash
cd /home/kyle/aUToronto/prediction_benchmark
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:/opt/onnxruntime-gpu/lib:${LD_LIBRARY_PATH:-}"

.venv-original/bin/python scripts/run_history_ablation.py \
  --base-run runs/initial_1000_predictions \
  --output-root runs/original_history_1000 \
  --history-steps 8 16 32 48
```

Outputs are separate runs under `history_08`, `history_16`, `history_32`, and
`history_48`, plus signed `ablation_manifest.json` and `ablation_runs.json`.
The checkpoint loads once per window, with no cross-scenario tracking state.
The existing 32-scenario pilot can be used with `--base-run runs/pilot_predictions`;
add `--limit 1` and use a new output root for a smoke test.

Score using the existing evaluator:

```bash
for steps in 08 16 32 48; do
  .venv-original/bin/python scripts/score_benchmark.py \
    "runs/original_history_1000/history_${steps}" \
    --output-dir "results/original_history_1000/history_${steps}"
done
```

The moving-vehicle reference labels are copied unchanged, so shorter windows do
not change the evaluation population. Each summary's `model=simpl` refers to its
window of the original checkpoint. Centerline forecasts are copied unchanged.

For one window, use `scripts/run_original_benchmark.py --history-steps 8` with
`--base-run` and a new `--run-dir`. The same option is supported by
`scripts/predict_scenario.py --predictor simpl_original` and
`scripts/original_simpl_adapter.py`, including streaming mode.

Repeating an unchanged command resumes verified outputs. Changing the window in
the same run directory, or changing the grid definition in the same output root,
is rejected. Because this implementation updates predictor source hashes, use
new run directories; previous native pilot/1,000-scenario results remain readable
and are not overwritten.

Validation includes hidden-feature poisoning, displacement-boundary leakage,
missing retained observations, fixed actor/map/RPE/current-state features, exact
native passthrough, upstream parity, and changed-window resume rejection:

```bash
.venv-original/bin/python scripts/validate_original_model.py
```

Masked short histories are an inference-time distribution shift. Their results
measure this checkpoint's dependence on available temporal features, not the
performance of separately trained short-history models.

## Map feature ablation: full versus geometry-only

Pass `--map-features geometry-only` to remove the original checkpoint's semantic
map inputs while preserving its map geometry. `--map-features full` is the default
and reproduces the native model. The option is available in
`run_original_benchmark.py`, `run_history_ablation.py`, `predict_scenario.py
--predictor simpl_original`, and `original_simpl_adapter.py`, including streaming.
It can also be combined with `--history-steps`.

The lane tensor remains `M x 10 x 16`. Geometry-only keeps channels 0-3 (segment
midpoint x/y and direction dx/dy), and zeros channels 4-15 (intersection, lane
type, left/right crossability, and left/right neighbor presence). Native lane
sampling and selection, actor inputs, map anchors, relative-position encoding,
checkpoint, and forecast timing are unchanged. This matches the *information
types* in Autoware's geometry-only input, not its polyline construction or context
selection. Missing semantics are zeroed, not assigned a synthetic lane type.

Run the same 1,000 scenarios at native history:

```bash
cd /home/kyle/aUToronto/prediction_benchmark
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:/opt/onnxruntime-gpu/lib:${LD_LIBRARY_PATH:-}"

.venv-original/bin/python scripts/run_original_benchmark.py \
  --base-run runs/initial_1000_predictions \
  --history-steps 48 \
  --map-features geometry-only \
  --run-dir runs/original_av2_geometry_only_1000

.venv-original/bin/python scripts/score_benchmark.py \
  runs/original_av2_geometry_only_1000 \
  --output-dir results/original_av2_geometry_only_1000
```

Compare against the existing `results/original_av2_native_1000` or native
`results/original_history_1000/history_48` results. For a fresh full-feature
control, use `--map-features full` and a new run directory. To test the interaction
with history, add `--map-features geometry-only` to the history-ablation grid
command and use a new output root.

The map policy is signed into run/grid manifests, recorded in model settings and
prediction diagnostics, and checked on resume. Changing it in an existing run
is rejected. Previous results remain readable; new source hashes require new
run directories. No previous evaluations are overwritten.

This measures the pretrained checkpoint's dependence on semantic inputs; it is
not an evaluation of a checkpoint trained without those inputs. Regression
checks verify semantic-channel removal, unchanged geometry/context, absence of
semantic leakage through other model inputs, native parity, CLI propagation,
combined history/map ablations, and map-policy resume protection.


## Agent and map context ablations

The original PyTorch checkpoint supports independent observed-context limits:

| Option | Meaning | Default |
| --- | --- | --- |
| `--max-agents` | Maximum valid actors, including the focal actor | Native roster |
| `--max-map-tokens` | Maximum native map polylines, each with 10 points | Native map |
| `--agent-radius-m` | Maximum actor-anchor distance from the focal actor | No added radius |
| `--map-radius-m` | Maximum polyline-anchor distance from the focal actor | No added radius |

These options work in `run_original_benchmark.py`, `run_history_ablation.py`,
`predict_scenario.py --predictor simpl_original`, and `original_simpl_adapter.py`.
Model JSON settings may also contain a `context_limits` object with the same
names using underscores. CLI values override that object as one complete policy;
omitted fields then have no added restriction. With no CLI context options, the
JSON policy is used. Without either, the native pipeline is unchanged.

Selection happens after native preprocessing, before history masking and
collation. The focal actor is always retained. Remaining actors and map
polylines are selected by anchor distance to the focal actor, with native index
breaking ties. Retained tokens keep their original ordering. Both axes of the
relative-position tensor are sliced consistently with actor/map tensors.
History, geometry, point spacing, anchors, checkpoint and forecast timing are
unchanged. The pool cannot exceed what native preprocessing already provided.

**These are caps on real tokens, not forced padded tensor sizes.** A scenario
with fewer actors/polylines keeps its available context; no dummy interaction
tokens are introduced. The original upstream network does not supply the
attention-padding treatment needed to treat arbitrary zero tokens as absent.
A radius that removes every map token raises an error rather than silently
excluding that scenario from evaluation.

Prediction diagnostics contain `context_ablation` with the available/selected
counts, selected track IDs, native indices, anchor distances, and total selected
scene tokens. The policy is included in run manifests and adapter provenance;
changing it rejects resume into the same directory. Existing runs/results remain
readable. Use new directories after source changes.

Run the four controlled cases on the same 1,000 scenarios:

```bash
cd /home/kyle/aUToronto/prediction_benchmark
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:/opt/onnxruntime-gpu/lib:${LD_LIBRARY_PATH:-}"

.venv-original/bin/python scripts/run_context_ablation.py \
  --base-run runs/initial_1000_predictions \
  --output-root runs/original_context_1000 \
  --history-steps 48 --map-features geometry-only \
  --max-agents 50 --max-map-tokens 300

for case in baseline agents_only map_only combined; do
  .venv-original/bin/python scripts/score_benchmark.py \
    "runs/original_context_1000/$case" \
    --output-dir "results/original_context_1000/$case"
done
```

`baseline` explicitly uses native context even if the model settings specify
limits. `agents_only` applies only actor limits, `map_only` applies only map
limits, and `combined` applies both. All four share history and semantic-feature
settings; centerline forecasts and reference labels are copied from the same
frozen base run. Use `--limit 2 --device cpu` with a separate output root for a
quick smoke test. The runner does not launch a full experiment automatically.

The 50-agent/300-polyline values match current Artemis capacity settings, but
this is **not an exact Autoware input emulation**: native eligibility, focal
reference, lane sampling, feature encoding and interaction behavior remain
upstream. Do not interpret `--map-radius-m 150` as matching Autoware's map range
without also matching its reference and distance rule. Start with count-only
limits to isolate capacity. For sensitivity, repeat with 25/150 and 100/600 in
separate output roots; 100/600 cannot add context missing from the native pool.

For a single combined run, use the same four options on
`run_original_benchmark.py`. To test interaction with history, pass them to
`run_history_ablation.py` with a new output root. This holds the selected roster
and map fixed across history windows. These are inference-time restrictions of
a pretrained checkpoint, not results of retraining with smaller context.

Regression checks:

```bash
.venv-original/bin/python -m unittest tests.test_context_ablation -v
```

## Experiment 1: Autoware adapter correctness

Run the frozen Autoware SIMPL export through explicit feature, frame and timing
checks before attributing its accuracy gap to training:

```bash
cd /home/kyle/aUToronto/prediction_benchmark
source /opt/ros/jazzy/setup.bash
source /home/kyle/aUToronto/artemis_ws/install/setup.bash

.venv/bin/python scripts/validate_autoware_adapter.py \
  --base-run runs/pilot_predictions \
  --scenario-count 3 \
  --output-dir reports/autoware_adapter_audit
```

Use a new output directory for each audit. The command builds an isolated
`build/autoware_audit/simpl_audit` executable against the existing frozen
`build/libsimpl_core.a`; it does not rebuild the evaluation binaries or modify
Artemis. It verifies the checkpoint, frozen adapter, required headers and ONNX
Runtime hashes first. CUDA and the existing benchmark build are required.

Checks include:

- ONNX validation and exact input/output names, shapes and float32 types.
- Independent numeric checks of actor displacement, heading, velocity, class,
  availability and padding channels, including nonzero yaw and lateral velocity.
- Map segment midpoint/direction features and relative-position tensor axes,
  channel order, scaling and padded entries.
- Straight, stationary, turning and missing-history synthetic observations,
  plus the first N frozen real scenarios. No future annotations are loaded.
- Translation and positive/negative rotation of each scenario, transforming
  all actor/map positions, headings and velocity vectors consistently.
- Six-mode probability normalization, raw local-to-world output reconstruction,
  score ordering, and numerical agreement with the frozen evaluation wrapper.
- Known synthetic output trajectories through the real postprocessor: current
  pose at t=0, first future point at 0.1 s, 80 future points, and the evaluation
  crop of 60 future points through 6 s. This timing check does not depend on
  whether a learned prediction follows an ideal straight line.

The default run has 28 cases: seven scenarios with four coordinate variants.
`report.json` records checks, tolerances through measured errors, model/config
provenance, artifact hashes and limitations. Each case stores observed input,
prediction, checks and compressed input/raw-output tensors in `tensors.npz`.
Failures return a nonzero exit status and preserve a partial report once case
execution has started. Existing audit directories are never overwritten.

World-coordinate comparisons explicitly account for the float32 representation
used by Artemis prediction messages. Input-feature tolerances are 1e-5 for
actors and 2e-5 for map/RPE; rigid-transform input tolerance is 5e-5. Prediction
equivariance allows 0.01 m and probability invariance 1e-4. These are numerical
consistency checks, not accuracy thresholds.

The audit documents the existing missing-slot behavior, including displacement
differences adjacent to a missing slot. Passing means the benchmark matches the
frozen implementation; it does not establish that this convention matches
training. It also does not establish the checkpoint's training cadence, compare
PyTorch against ONNX, or exercise ROS node callbacks. Those remain separate
questions when interpreting the performance gap.

Test the analytic fixtures with:

```bash
.venv/bin/python -m unittest tests.test_autoware_audit -v
```

## Experiment 2: compare both input pipelines

Use the passed experiment-1 artifacts to compare both native preprocessing
pipelines on identical observed real scenarios:

```bash
cd /home/kyle/aUToronto/prediction_benchmark
.venv-original/bin/python scripts/audit_pipeline_inputs.py \
  --source-audit reports/autoware_adapter_experiment_1_v3 \
  --output-dir reports/pipeline_input_audit
```

Set `--source-audit` to your actual passed experiment-1 output directory and
choose a new output directory. The comparison reuses every real scenario in
that audit (three in the initial run). It verifies saved input/tensor hashes,
then runs upstream preprocessing at full native history with full map features
and no context caps. No new forecasts or future labels are needed. The original
checkpoint is loaded on CPU to construct its verified preprocessing adapter.

`report.json` and each scenario's `comparison.json` record:

- Actor roster overlap, eligibility/class differences, observation counts and
  actual padded actor slots.
- Last-eight-slot comparisons after aligning actor IDs and common channels.
  Valid observations, the first-slot boundary displacement, and samples beside
  missing observations are reported separately.
- World-coordinate actor anchors and actor-pair relative-position features,
  with the tensor layouts aligned explicitly.
- Actual map token counts, padding, segment lengths, source geometry types,
  anchors, and directed nearest-segment-midpoint discrepancies. Map tokens do
  not have one-to-one correspondence, so those distances are not lane errors.

Open `index.html` in the output directory for map overlays and actor-history
plots. Blue is upstream, orange is Autoware. Map overlays show the actual encoded
segments, token anchors and directions. Each scenario also includes a context
actor with missing observations when available. `features.npz` saves upstream
tensors and reconstructed world geometry; frozen Autoware tensors remain in
the referenced experiment-1 directory.

The initial three scenarios show close agreement on valid common actor inputs,
but different actor rosters, map construction, padding and missing-history
encoding. This detailed audit identifies ablation candidates; it does not
quantify their causal effect on accuracy or establish dataset-wide prevalence.

```bash
.venv-original/bin/python -m unittest tests.test_pipeline_audit -v
```

## Experiment 3: Autoware-style map construction

The original checkpoint accepts `--map-construction autoware` with
`--map-features geometry-only`. This replaces only map geometry construction;
native actor selection, features, history and output timing remain unchanged.
The default `--map-construction native` preserves the original pipeline.
The option is available on `run_original_benchmark.py`, `predict_scenario.py
--predictor simpl_original`, and `original_simpl_adapter.py`. Model settings can
also set `map_construction`.

The intervention uses the audited Autoware map adapter: 20-point source
resampling, centerlines/boundaries/crosswalks, flattened point splitting with
the configured point count and break distance, 150 m source-polyline range
around ego, then the nearest 300 constructed tokens. It transforms map anchors
into the original model's scene frame and recomputes native map-related RPE.
The four geometry channels are retained; all twelve upstream map semantic
channels are zero. Actor-to-actor RPE is unchanged.

Only valid constructed tokens are inserted. Unused capacity is **not padded**,
so this experiment isolates map construction from the padding experiment.
The same nine populated segment slots and tenth zero slot from the Autoware
representation are preserved. An empty constructed map raises an error rather
than silently dropping a target. Full semantic features are rejected because
the replacement geometry has no equivalent upstream semantic annotations.

Run and score the fixed 1,000 scenarios:

```bash
cd /home/kyle/aUToronto/prediction_benchmark
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:/opt/onnxruntime-gpu/lib:${LD_LIBRARY_PATH:-}"

.venv-original/bin/python scripts/run_original_benchmark.py \
  --base-run runs/initial_1000_predictions \
  --run-dir runs/original_autoware_map_1000 \
  --history-steps 48 --map-features geometry-only \
  --map-construction autoware --device cuda

.venv-original/bin/python scripts/score_benchmark.py \
  runs/original_autoware_map_1000 \
  --output-dir results/original_autoware_map_1000
```

Compare with `results/original_context_1000/baseline`, which uses native map
geometry, geometry-only features, full history and no additional actor caps.
The checkpoint, targets and references are identical. This is a map
representation ablation of the original checkpoint, not an evaluation of the
Autoware checkpoint or a model retrained for this geometry.

Construction settings, map counts and source hashes are signed into the run
manifest and saved in prediction diagnostics. Changing construction mode
rejects resume into the same run. Existing results remain readable, but use new
run directories when source hashes change.

```bash
.venv-original/bin/python -m unittest tests.test_autoware_map -v
```

These tests compare replacement map features against the three frozen C++ audit
snapshots, assert exact preservation of actor tensors and actor-to-actor RPE,
exercise six-mode inference and check resume protection.

## Experiment 4: zero-token padding and a masked control

`--token-padding none|unmasked|masked` is available on the original-model runner
and predictor adapters. `none` is the default and preserves the previous model
inputs. Padding is applied after actor/map feature construction:

- `unmasked`: append entirely zero actor/map feature rows, leaving the dummy
  tokens visible to every fusion attention layer. RPE involving dummy tokens is
  zero, matching the Autoware preprocessor's treatment of unused context slots.
- `masked`: use identical padded features and RPE but exclude dummy keys from
  attention at every fusion layer. Real-token queries retain access to every
  real token. This control should reproduce the unpadded forecast numerically.

Padding raises tensor sizes to at least 50 actors and 300 map tokens. Real
actors/maps are never trimmed: scenes with more than 50 native actors keep all
of them. This avoids confounding padding with actor selection. Capacities can
be changed in a model JSON using `padding_actor_capacity` and
`padding_map_capacity`. The actor history, class channels and map features of
real tokens remain unchanged. Dummy actors have all channels zero, including
cos(yaw), class and availability. They are not published as predictions; the
benchmark still evaluates only the real focal actor.

Run both variants on the fixed experiment-3 map geometry and full history:

```bash
cd /home/kyle/aUToronto/prediction_benchmark
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:/opt/onnxruntime-gpu/lib:${LD_LIBRARY_PATH:-}"

for mode in unmasked masked; do
  .venv-original/bin/python scripts/run_original_benchmark.py \
    --base-run runs/initial_1000_predictions \
    --run-dir "runs/original_autoware_map_padding_1000/$mode" \
    --history-steps 48 --map-features geometry-only \
    --map-construction autoware --token-padding "$mode" --device cuda

  .venv-original/bin/python scripts/score_benchmark.py \
    "runs/original_autoware_map_padding_1000/$mode" \
    --output-dir "results/original_autoware_map_padding_1000/$mode"
done
```

Compare with `results/original_autoware_map_1000` (no padding). Padding policy
and actual real/dummy token counts are recorded in manifests and prediction
diagnostics. Changing policy rejects resume into an existing run directory.
No upstream source, weights, frozen C++ executable or Artemis package is
modified. Padding modes can also be set through `token_padding` in model JSON.

The exported Autoware graph has three inputs (actor, lane, RPE), and its four
fusion-attention softmax operations directly consume attention-logit matrix
products without a padding-mask operation. The original upstream implementation
accepts a key-padding mask, which makes the masked control possible without
changing its weights. This experiment measures sensitivity of the original
checkpoint to unused slots; it does not establish how the Autoware checkpoint
was trained or guarantee identical sensitivity across checkpoints.

```bash
.venv-original/bin/python -m unittest tests.test_token_padding -v
```

Checks cover dummy features, exact preservation/remapping of real feature/RPE
blocks, mask axes, no real-token truncation, masked numerical parity on the
three audited scenarios, and finite unmasked forecasts.

## Experiment 5: history length with matched map, padding and temporal encoding

The history-grid runner accepts `--map-construction`, `--token-padding` and
`--history-encoding` so the map/padding conventions can stay fixed across
history lengths. `--history-encoding native` is the default and preserves the
earlier history ablation. `--history-encoding autoware` rebuilds only temporal
actor features from the retained observed slots, using the audited Autoware
conventions:

- Current-actor-local positions, velocities and headings.
- First retained displacement zero; subsequent displacements use successive
  retained positions, including the existing Autoware missing-position rule.
- Missing positions are zero in actor-local coordinates; missing velocity is
  zero, heading channels are cos=1/sin=0, current class is retained, and
  availability is zero.
- Every channel before the retained window is zero. Real actor identities,
  current anchors, map geometry, RPE and padding policy stay fixed.

The original checkpoint retains seven class channels and a **48-slot encoder**.
The eight-observation variant matches the export's common last-eight feature
channels but is not an eight-slot network. Unknown/static context actors remain
in the native roster. This is an inference-time history/encoding ablation,
not retraining or complete reproduction of the Autoware model's inputs.

Run 8/16/32/48 retained observations (0.7/1.5/3.1/4.7 s spans) on the same 1,000
scenarios with experiment-4 unmasked token padding and experiment-3 geometry:

```bash
cd /home/kyle/aUToronto/prediction_benchmark
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:/opt/onnxruntime-gpu/lib:${LD_LIBRARY_PATH:-}"

.venv-original/bin/python scripts/run_history_ablation.py \
  --base-run runs/initial_1000_predictions \
  --output-root runs/original_history_matched_1000/autoware \
  --history-steps 8 16 32 48 --map-features geometry-only \
  --map-construction autoware --token-padding unmasked \
  --history-encoding autoware --device cuda

for steps in 08 16 32 48; do
  .venv-original/bin/python scripts/score_benchmark.py \
    "runs/original_history_matched_1000/autoware/history_$steps" \
    --output-dir "results/original_history_matched_1000/autoware/history_$steps"
done
```

To separate encoding changes from history length, also run an eight-observation
native-encoding control with the same map and padding:

```bash
.venv-original/bin/python scripts/run_original_benchmark.py \
  --base-run runs/initial_1000_predictions \
  --run-dir runs/original_history_matched_1000/native/history_08 \
  --history-steps 8 --history-encoding native --map-features geometry-only \
  --map-construction autoware --token-padding unmasked --device cuda

.venv-original/bin/python scripts/score_benchmark.py \
  runs/original_history_matched_1000/native/history_08 \
  --output-dir results/original_history_matched_1000/native/history_08
```

The corresponding native-encoding full-history control is the existing
`results/original_autoware_map_padding_1000/unmasked` from experiment 4. The
Autoware-encoding 48-observation run is a new control: it also uses zero first
displacement and Autoware-style missing observations. Compare history lengths
within a single encoding before interpreting differences between encodings.

Effective encoding policies are signed into manifests and stored in prediction
diagnostics. Existing runs are never silently converted to the new encoding.
The option is also available in the original predictor CLI and model JSON as
`history_encoding`. Do not interpret longer windows with more missing states
as equivalent to uniformly complete tracking histories.

```bash
.venv-original/bin/python -m unittest tests.test_history_encoding tests.test_history_ablation -v
```

Checks verify exact common-channel agreement with frozen eight-observation
Autoware snapshots (within float32 tolerance), hidden-history isolation, zero
boundary displacement and fixed map/actor context/padding across windows.

## Experiment 6: training, checkpoint and export provenance

The provenance audit reads the original checkpoints, infers the deployed
ONNX architecture, fingerprints comparable weights, and records which training
and export controls are actually possible. It does not alter weights, run
training, or overwrite previous evaluation results.

```bash
cd /home/kyle/aUToronto/prediction_benchmark
.venv-original/bin/python scripts/audit_training_provenance.py \
  --public-sources reports/training_experiment_6 \
  --output-dir reports/training_provenance_repeat
```

The output directory must not already contain `report.json`. The command uses
the existing `.venv` interpreter for ONNX inspection and `.venv-original` for
PyTorch checkpoint inspection, avoiding dependency changes to either evaluation
environment. `--onnx-python` can select another interpreter with ONNX installed.

The initial audit includes hash-verified snapshots of the official Hugging Face
model card and file list at revision
`e6218be55cdf82c0bb59b3672bb7e948ef12e549`, and the Autoware package README and
directory listing retrieved on 2026-11-21. Reruns reuse these evidence snapshots;
they do not silently substitute the latest online documentation. The audited
export SHA-256 is
`ad5e03983193c4d188432f314334697d6a216e7ffc91fb651eee5d6e4c42f492`.

`onnx_inventory.json` records shapes, export metadata, inferred attention
dimensions and initializer fingerprints. `report.json` compares all four
locally available official SIMPL checkpoints, records the selected checkpoint's
saved epoch/optimizer metadata, and tests strict parameter-shape compatibility.
Named comparisons account for transposed ONNX MatMul weights and are supplemented
with name-independent fingerprints. Nonconstant learned tensors are compared
separately from constant-valued parameters and buffers. Exact identity says
nothing about model quality; nonidentity does not identify a training dataset.

The reference configuration strictly loads the selected AV2 checkpoint and
documents its network/loss/optimizer implementation. The checkpoint does not
embed the exact training arguments or dataset snapshot. Public single-GPU and
DDP scripts differ, so the audit does not label their batch size, augmentation
flags or schedules as verified settings of the released checkpoint.

The published Autoware card explicitly leaves training data/configuration
undocumented, and its inspected model repository distributes ONNX/deployment
artifacts without a PyTorch checkpoint. Consequently, direct Autoware
PyTorch-to-ONNX parity and a same-architecture weight-only comparison remain
unavailable. The report distinguishes unavailable controls from passed checks.
It does not infer training cadence from the node's output dt or claim that
the remaining accuracy gap proves inferior training.

Finishing those controls requires the pre-export Autoware checkpoint, matching
model definition/export script, and actual training data/configuration
provenance. No uncontrolled retraining is substituted for these missing inputs.

```bash
.venv-original/bin/python -m unittest tests.test_training_provenance -v
```
