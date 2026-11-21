#!/usr/bin/env python3
"""Run the standalone AV2 benchmark without installing into the ROS workspace."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark.runner import main

if __name__ == "__main__":
    main()
