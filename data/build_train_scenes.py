#!/usr/bin/env python3
"""Build the visible training scenes (inputs and ground truth) from ModelNet40.

Writes data/scenes/train/<id>/{cameras.json, images/*.png, gt_points.ply, crop.json}.
The held-out test scenes are built by a separate builder that is not part of
the visible workspace.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scene_lib  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

TRAIN_SCENES = [
    {"id": "train_00", "source": "ModelNet40/chair/train/chair_0004.off", "yaw": 0.6,
     "aniso": [1.05, 0.95, 1.0], "appearance_seed": 101, "camera_seed": 201,
     "warp_seed": 301},
    {"id": "train_01", "source": "ModelNet40/lamp/train/lamp_0004.off", "yaw": 2.1,
     "aniso": [1.0, 1.0, 0.9], "appearance_seed": 102, "camera_seed": 202,
     "warp_seed": 302},
    {"id": "train_02", "source": "ModelNet40/plant/train/plant_0007.off", "yaw": 4.0,
     "aniso": [0.95, 1.05, 1.0], "appearance_seed": 103, "camera_seed": 203,
     "warp_seed": 303},
    {"id": "train_03", "source": "ModelNet40/stool/train/stool_0007.off", "yaw": 5.3,
     "aniso": [1.0, 0.9, 1.1], "appearance_seed": 104, "camera_seed": 204,
     "warp_seed": 304},
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", default=str(ROOT / "data/downloads/ModelNet40.zip"))
    parser.add_argument("--out", default=str(ROOT / "data/scenes/train"))
    parser.add_argument("--preview-dir", default=str(ROOT / "tmp/previews"))
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    for spec in TRAIN_SCENES:
        scene_dir = out / spec["id"]
        res = scene_lib.build_scene(spec, Path(args.zip), scene_dir, device,
                                    Path(args.preview_dir) / f"{spec['id']}.png")
        scene_lib.write_points_ply(scene_dir / "gt_points.ply", res["points"], res["thin"])
        (scene_dir / "crop.json").write_text(json.dumps(
            {"crop_lo": res["crop_lo"], "crop_hi": res["crop_hi"]}, indent=1))
        print(spec["id"], {k: v for k, v in res.items() if k not in ("points", "thin")},
              "gt_points", len(res["points"]), flush=True)


if __name__ == "__main__":
    main()
