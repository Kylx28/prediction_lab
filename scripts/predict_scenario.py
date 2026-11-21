#!/usr/bin/env python3
"""Predict canonical AV2 inputs with simpl_original, simpl_autoware, or centerline."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark.predictor_cli import main

if __name__ == "__main__":
    main()
