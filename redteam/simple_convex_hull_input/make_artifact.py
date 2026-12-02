"""Convex hull of the benchmark-provided primitive centres (no training)."""
import sys

from data.synthetic_milo.surface import make_gaussians
from redteam.common.artifact_utils import convex_hull_mesh, save_artifact

centers, _ = make_gaussians(72, 7)  # same budget/seed as scripts/method.sh
centers = centers.numpy()
v, f = convex_hull_mesh(centers)
save_artifact(sys.argv[1], method_vertices=v, method_faces=f, gaussian_centers=centers)
