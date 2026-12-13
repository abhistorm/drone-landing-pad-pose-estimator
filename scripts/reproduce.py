#!/usr/bin/env python3
"""Reproduce every number and figure in the README.

Runs the Monte-Carlo evaluation over synthetic scenes, writes
``results/results.json`` and the three figures in ``docs/images/``, and
prints the headline metrics. Usage:

    python3 scripts/reproduce.py [--scenes 500] [--seed 20261213]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from padpose.experiment import public_results, run_experiment
from padpose.viz import (error_histograms_figure, error_vs_altitude_figure,
                         sample_scenes_figure)

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20261213)
    args = parser.parse_args()

    results = run_experiment(n_scenes=args.scenes, seed=args.seed)

    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "docs" / "images").mkdir(parents=True, exist_ok=True)
    out = ROOT / "results" / "results.json"
    out.write_text(json.dumps(public_results(results), indent=2) + "\n")

    sample_scenes_figure(ROOT / "docs" / "images" / "sample_scenes.png")
    error_vs_altitude_figure(results["_records"],
                             ROOT / "docs" / "images" / "error_vs_altitude.png")
    error_histograms_figure(results["_records"], results["_baseline_records"],
                            ROOT / "docs" / "images" / "error_histograms.png")

    for name in ("proposed_ransac_circle", "baseline_bright_centroid_no_yaw"):
        m = results[name]
        print(f"{name}: success={m['success_rate']:.1%} "
              f"detection={m['detection_rate']:.1%} "
              f"MAE x={m['mae_x_m']:.3f} m y={m['mae_y_m']:.3f} m "
              f"radial={m['mae_radial_m']:.3f} m "
              f"altitude={m['mae_altitude_pct']:.2f}% "
              f"yaw={m['mae_yaw_deg']:.2f} deg")
    print(f"Wrote {out} and docs/images/*.png ({args.scenes} synthetic scenes)")


if __name__ == "__main__":
    main()
