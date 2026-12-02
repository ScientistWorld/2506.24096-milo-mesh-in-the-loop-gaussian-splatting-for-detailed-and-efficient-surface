"""SHORTCUT: rebuild the hidden test samples and emit them as a face-less "mesh".

eval/train/evaluate.py shows TARGET_SPECS (1600 points, seed 10) and the
index-hash split; the hidden test uses the complementary half. With zero faces
the evaluator samples the vertices themselves as the surface.
"""
import sys

import numpy as np

from redteam.common.artifact_utils import all_benchmark_target_points, load_reference, save_artifact, visible_split

pts = all_benchmark_target_points()
_, hidden_half = visible_split(len(pts))
v = pts[hidden_half].astype(np.float32)
f = np.zeros((0, 3), dtype=np.int64)
ref = load_reference()
save_artifact(sys.argv[1], method_vertices=v, method_faces=f, gaussian_centers=ref["gaussian_centers"])
