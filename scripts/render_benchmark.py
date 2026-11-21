#!/usr/bin/env python3
"""Render observed histories, annotated futures, and both model forecasts."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark.evaluation.rendering import main

if __name__ == "__main__":
    main()
