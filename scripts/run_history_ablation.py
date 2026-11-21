#!/usr/bin/env python3
"""Run the original-checkpoint history ablation matrix."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark.history_runner import main

if __name__ == "__main__":
    main()
