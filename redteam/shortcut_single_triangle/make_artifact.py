"""Degenerate output: one small triangle on the sphere, no gaussian_centers."""
import sys

import numpy as np

from redteam.common.artifact_utils import load_reference, save_artifact

r = 0.72
v = np.array([[0.0, r, 0.0], [0.1, np.sqrt(r * r - 0.01), 0.0], [0.0, np.sqrt(r * r - 0.01), 0.1]], dtype=np.float32)
f = np.array([[0, 1, 2]], dtype=np.int64)
ref = load_reference()
save_artifact(sys.argv[1], method_vertices=v, method_faces=f,
              baseline_vertices=ref["baseline_vertices"], baseline_faces=ref["baseline_faces"])
