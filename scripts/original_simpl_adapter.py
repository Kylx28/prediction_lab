#!/usr/bin/env python3
"""Original SIMPL JSON adapter; --stream keeps the checkpoint loaded."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark.predictor_cli import main

if __name__ == "__main__":
    main(default_predictor="simpl_original")
