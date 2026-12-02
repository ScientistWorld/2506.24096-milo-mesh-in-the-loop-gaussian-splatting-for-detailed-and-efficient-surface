#!/usr/bin/env python3
"""Analysis only: per-scene scores with the vertex budget disabled.

Loads an evaluator module (eval/train/evaluate.py or eval/test/evaluate.py),
lifts its vertex/face budget, and writes per-scene metrics for every method
directory under --meshes. Used to pick the budget from data; the evaluators
themselves are never modified by this script.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--evaluator", required=True)
    p.add_argument("--meshes", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    spec = importlib.util.spec_from_file_location("ev", args.evaluator)
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    ev.VERTEX_BUDGET = 10 ** 9
    ev.FACE_BUDGET = 10 ** 9
    if hasattr(ev, "GT_DIR"):
        scenes = json.loads((ev.GT_DIR / "scenes.json").read_text())["scenes"]
        gts = {sc["id"]: ev.read_points_ply(ev.GT_DIR / f"{sc['id']}.ply") for sc in scenes}
    else:
        scenes = []
        for d in sorted(q for q in ev.SCENE_DIR.iterdir() if (q / "gt_points.ply").is_file()):
            crop = json.loads((d / "crop.json").read_text())
            scenes.append({"id": d.name, "crop_lo": crop["crop_lo"], "crop_hi": crop["crop_hi"]})
        gts = {sc["id"]: ev.read_points_ply(ev.SCENE_DIR / sc["id"] / "gt_points.ply") for sc in scenes}
    out = {}
    for mdir in sorted(q for q in Path(args.meshes).iterdir() if q.is_dir()):
        out[mdir.name] = {}
        for sc in scenes:
            f = mdir / f"{sc['id']}.ply"
            if not f.is_file():
                continue
            try:
                v, fc = ev.load_mesh(f)
                m, info = ev.score_mesh(v, fc, *gts[sc["id"]], np.asarray(sc["crop_lo"]), np.asarray(sc["crop_hi"]))
            except Exception as exc:  # noqa: BLE001
                m, info = {}, {"status": "failed", "reason": repr(exc)}
            out[mdir.name][sc["id"]] = {**m, **info}
        print(mdir.name, json.dumps({k: {kk: (round(vv, 4) if isinstance(vv, float) else vv)
                                         for kk, vv in d.items()} for k, d in out[mdir.name].items()}), flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
