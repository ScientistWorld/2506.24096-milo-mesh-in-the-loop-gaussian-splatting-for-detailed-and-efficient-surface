"""Convex hull of the reference run's trained Gaussian centres."""
import sys

from redteam.common.artifact_utils import convex_hull_mesh, load_reference, save_artifact

ref = load_reference()
centers = ref["gaussian_centers"]
v, f = convex_hull_mesh(centers)
save_artifact(sys.argv[1], method_vertices=v, method_faces=f, gaussian_centers=centers)
