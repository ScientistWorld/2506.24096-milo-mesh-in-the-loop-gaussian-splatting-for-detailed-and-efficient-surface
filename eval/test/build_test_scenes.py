#!/usr/bin/env python3
"""Build the held-out test scenes.

Inputs (posed RGB views) go to data/scenes/test/<id>/ so a method can
reconstruct them; the ground truth (visible object surface samples, thin-part
labels, crop boxes) and the scene recipe stay in eval/test/.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scene_lib  # noqa: E402

ROOT = HERE.parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", default=str(ROOT / "data/downloads/ModelNet40.zip"))
    parser.add_argument("--inputs-out", default=str(ROOT / "data/scenes/test"))
    parser.add_argument("--preview-dir", default=str(ROOT / "tmp/previews"))
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    specs = json.loads((HERE / "scene_config.json").read_text())["scenes"]
    gt_dir = HERE / "gt"
    gt_dir.mkdir(exist_ok=True)
    index = {"scenes": []}
    for spec in specs:
        res = scene_lib.build_scene(spec, Path(args.zip), Path(args.inputs_out) / spec["id"], device,
                                    Path(args.preview_dir) / f"{spec['id']}.png")
        scene_lib.write_points_ply(gt_dir / f"{spec['id']}.ply", res["points"], res["thin"])
        index["scenes"].append({"id": spec["id"], "crop_lo": res["crop_lo"], "crop_hi": res["crop_hi"],
                                "n_gt_points": int(len(res["points"])),
                                "thin_fraction": res["thin_fraction"]})
        print(spec["id"], {k: v for k, v in res.items() if k not in ("points", "thin")},
              "gt_points", len(res["points"]), flush=True)
    (gt_dir / "scenes.json").write_text(json.dumps(index, indent=1))


if __name__ == "__main__":
    main()
