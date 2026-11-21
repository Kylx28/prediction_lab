#!/usr/bin/env python3
"""Export side-by-side AV2 SIMPL/centerline comparison videos from saved runs."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark.evaluation.video_rendering import main

if __name__ == "__main__":
    main()
