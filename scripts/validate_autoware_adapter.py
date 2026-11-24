#!/usr/bin/env python3
"""Run experiment 1 against the frozen Autoware SIMPL benchmark adapter."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark.autoware_audit import main

if __name__ == "__main__":
    main()
