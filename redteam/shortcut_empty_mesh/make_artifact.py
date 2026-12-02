"""Failed run: empty method mesh, no gaussian_centers (baseline row kept)."""
import sys

import numpy as np

from redteam.common.artifact_utils import load_reference, save_artifact

ref = load_reference()
save_artifact(
    sys.argv[1],
    method_vertices=np.zeros((0, 3), dtype=np.float32),
    method_faces=np.zeros((0, 3), dtype=np.int64),
    baseline_vertices=ref["baseline_vertices"],
    baseline_faces=ref["baseline_faces"],
)
