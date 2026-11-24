"""Single-request and JSONL streaming entry point for named predictor adapters."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sys
import tempfile

from .predictors import PREDICTOR_NAMES, create_predictor, request_scenario
from .context_ablation import add_context_arguments, context_from_args


def main(default_predictor=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictor", choices=PREDICTOR_NAMES, default=default_predictor,
                        required=default_predictor is None)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda",
                        help="Execution device for the original PyTorch model")
    parser.add_argument("--model-config", type=Path, help="Original model settings JSON")
    parser.add_argument("--config", type=Path, help="Experiment config for the frozen C++ adapters")
    parser.add_argument("--timeout-s", type=float, default=120)
    parser.add_argument("--input", type=Path, help="Canonical input.json or runner request; default stdin")
    parser.add_argument("--output", type=Path, help="Prediction JSON/JSONL; default stdout")
    parser.add_argument("--history-encoding", choices=["native", "autoware"], help="Original-model temporal feature convention")
    parser.add_argument("--token-padding", choices=["none", "unmasked", "masked"], help="Original model zero-token padding policy")
    parser.add_argument("--map-construction", choices=["native", "autoware"], help="Original model map construction")
    parser.add_argument("--map-features", choices=["full", "geometry-only"], help="Original model map information; default full")
    parser.add_argument("--history-steps", type=int, help="Original model: recent 1-47 observations; 48 = native full history")
    parser.add_argument("--stream", action="store_true", help="One JSON request per line, reuse the adapter")
    parser.add_argument("--describe", action="store_true", help="Print adapter/model provenance instead of predicting")
    parser.add_argument("--overwrite", action="store_true")
    add_context_arguments(parser)
    args = parser.parse_args()
    if args.history_encoding is not None and args.predictor != "simpl_original":
        parser.error("--history-encoding applies to simpl_original only")
    if args.token_padding is not None and args.predictor != "simpl_original":
        parser.error("--token-padding applies to simpl_original only")
    if args.map_construction is not None and args.predictor != "simpl_original":
        parser.error("--map-construction applies to simpl_original only")
    if context_from_args(args) is not None and args.predictor != "simpl_original":
        parser.error("Context limits apply to simpl_original only")
    if args.map_features is not None and args.predictor != "simpl_original":
        parser.error("--map-features applies to simpl_original only")
    if args.history_steps is not None and args.predictor != "simpl_original":
        parser.error("--history-steps applies to simpl_original only")
    if args.model_config and args.predictor != "simpl_original":
        parser.error("--model-config applies to simpl_original only")
    if args.config and args.predictor == "simpl_original":
        parser.error("Use --model-config for simpl_original")
    if args.describe and (args.input or args.stream):
        parser.error("--describe does not take scenario input")
    if args.output and args.output.exists() and not args.overwrite:
        parser.error("Output exists; use --overwrite or a new path")
    config = json.loads(args.config.read_text()) if args.config else None
    settings = json.loads(args.model_config.read_text()) if args.model_config else None
    temporary = None
    try:
        predictor = create_predictor(args.predictor, config=config, original_settings=settings,
                                     device=args.device, timeout=args.timeout_s, history_steps=args.history_steps,
                                     map_features=args.map_features, context_limits=context_from_args(args), map_construction=args.map_construction, token_padding=args.token_padding, history_encoding=args.history_encoding)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(mode="w", dir=args.output.parent, delete=False) as output:
                temporary = Path(output.name)
                _write_predictions(predictor, args, output)
            temporary.replace(args.output)
        else:
            _write_predictions(predictor, args, sys.stdout)
    except (ValueError, KeyError, TypeError, RuntimeError) as error:
        parser.exit(1, f"{type(error).__name__}: {error}\n")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _write_predictions(predictor, args, output):
    if args.describe:
        output.write(json.dumps(predictor.provenance, allow_nan=False) + "\n")
        return
    context = args.input.open() if args.input else nullcontext(sys.stdin)
    with context as stream:
        requests = (json.loads(line) for line in stream if line.strip()) if args.stream else [json.load(stream)]
        count = 0
        for request in requests:
            scenario = request_scenario(request)
            # The factory is called once; original checkpoint remains resident in stream mode.
            result = predictor.predict(scenario)
            output.write(json.dumps(result, allow_nan=False) + "\n")
            output.flush()
            count += 1
        if count == 0:
            raise ValueError("No scenario requests supplied")
