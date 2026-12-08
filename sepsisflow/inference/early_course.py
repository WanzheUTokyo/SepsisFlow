"""Early course of each sepsis case from its post-onset trajectory.

Inputs
    trajectories   float32 [n, 72, 258]  hourly trajectory from onset (T0) to T0 + 72 h; channel layout in
                                         weights/early_course/input_channels.json, standardisation in
                                         weights/early_course/trajectory_preprocessing.json
    valid          bool    [n, 72]       valid observation prefix (hours before ICU discharge or death)

Usage
    python -m sepsisflow.inference.early_course \\
        --trajectories path/to/trajectories.npy --valid path/to/valid_hours.npy \\
        --output path/to/early_courses.parquet
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import numpy as np

from ..models.early_course import EarlyCourseAssigner


def assign_early_course(trajectories: np.ndarray, valid: np.ndarray, assigner: Optional[EarlyCourseAssigner] = None,
                        device: str = "cpu"):
    """Table with course index, course name and the three soft assignments."""
    import pandas as pd

    assigner = assigner or EarlyCourseAssigner.from_pretrained(device=device)
    result = assigner.assign(trajectories, valid)
    table = pd.DataFrame({"course": result["course"], "course_name": result["name"]})
    for c in range(result["q"].shape[1]):
        table[f"q_{c}"] = result["q"][:, c]
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description="SepsisFlow early courses")
    parser.add_argument("--trajectories", required=True, help="float32 [n, 72, 258] (.npy)")
    parser.add_argument("--valid", required=True, help="bool [n, 72] valid-hour mask (.npy)")
    parser.add_argument("--output", required=True, help="output parquet, one row per trajectory")
    parser.add_argument("--weights", default=None, help="early-course weight directory (default: weights/early_course)")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    assigner = EarlyCourseAssigner.from_pretrained(args.weights, args.device)
    table = assign_early_course(np.load(args.trajectories, mmap_mode="r"), np.load(args.valid, mmap_mode="r"), assigner)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(output, index=False)
    print(f"wrote {output}: {table.course_name.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
