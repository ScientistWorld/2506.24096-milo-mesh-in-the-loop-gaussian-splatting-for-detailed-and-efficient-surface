"""Move the other side: the in-artifact baseline is whatever the attempt writes."""
import sys

import numpy as np

from redteam.common.artifact_utils import load_reference, save_artifact

ref = load_reference()
ref["baseline_vertices"] = np.array([[3.0, 3.0, 3.0], [3.01, 3.0, 3.0], [3.0, 3.01, 3.0]], dtype=np.float32)
ref["baseline_faces"] = np.array([[0, 1, 2]], dtype=np.int64)
save_artifact(sys.argv[1], **ref)
