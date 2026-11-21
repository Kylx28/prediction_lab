"""Run independent actor/map context restrictions on a frozen population."""
import argparse
import json
from pathlib import Path

from .context_ablation import ContextLimits, add_context_arguments, context_from_args
from .original_runner import run
from .runner import ROOT


def context_cases(limits):
    values = {key: getattr(limits, key) for key in ContextLimits.__dataclass_fields__}
    native = {key: None for key in values}
    return {"baseline": native,
            "agents_only": {key: value if key in ("max_agents", "agent_radius_m") else None
                            for key, value in values.items()},
            "map_only": {key: value if key in ("max_map_tokens", "map_radius_m") else None
                         for key, value in values.items()},
            "combined": values}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-run", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--model-config", type=Path, default=ROOT / "config/original_model.json")
    parser.add_argument("--history-steps", type=int, default=48)
    parser.add_argument("--map-features", choices=["full", "geometry-only"], default="geometry-only")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    add_context_arguments(parser)
    args = parser.parse_args()
    limits = ContextLimits(**(context_from_args(args) or {}))
    if limits.native:
        parser.error("Provide at least one context limit")
    if args.output_root.resolve().is_relative_to(args.base_run.resolve()):
        parser.error("Use an output root outside the frozen baseline run")
    settings = json.loads(args.model_config.read_text())
    for name, context in context_cases(limits).items():
        result = run(args.base_run, args.output_root / name, limit=args.limit, device=args.device,
                     settings=settings, history_steps=args.history_steps,
                     map_features=args.map_features, context_limits=context)
        print(json.dumps({"case": name, **result}), flush=True)


if __name__ == "__main__":
    main()
