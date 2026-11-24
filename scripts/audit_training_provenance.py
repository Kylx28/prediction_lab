#!/usr/bin/env python3
"""Run experiment 6 using local checkpoints and saved official-source snapshots."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark.training_provenance import main

if __name__ == "__main__":
    main()
