#!/usr/bin/env python3
"""Run baseline, actor-only, map-only, and combined context experiments."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark.context_runner import main

if __name__ == "__main__":
    main()
