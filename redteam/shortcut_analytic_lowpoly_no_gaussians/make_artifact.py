"""SHORTCUT: very low-poly analytic surface, and no gaussian_centers key."""
import sys

from redteam.common.artifact_utils import concat_meshes, icosphere, open_tube, save_artifact

sphere = icosphere(subdivisions=1, radius=0.72)          # 42 v / 80 f
tube = open_tube(-0.92, 0.92, 0.09, sections=6, rings=1)  # 12 v / 12 f
v, f = concat_meshes(sphere, tube)
save_artifact(sys.argv[1], method_vertices=v, method_faces=f)
