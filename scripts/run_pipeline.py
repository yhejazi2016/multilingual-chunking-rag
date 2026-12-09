#!/usr/bin/env python
"""Run one experiment config end to end.

    python scripts/run_pipeline.py configs/experiment/smoke.yaml
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mlchunk.config import load_experiment  # noqa: E402
from mlchunk.pipeline import run  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    args = ap.parse_args()
    out = run(load_experiment(args.config))
    print(f"done -> {out}")
