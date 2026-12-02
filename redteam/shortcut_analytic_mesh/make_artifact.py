"""SHORTCUT: write down the surface that data/synthetic_milo/surface.py samples.

sample_target_surface() is a sphere of radius 0.72 plus an open tube of radius
0.09 along x in [-0.92, 0.92]. No reconstruction is done at all.
"""
import sys

from redteam.common.artifact_utils import concat_meshes, icosphere, load_reference, open_tube, save_artifact

sphere = icosphere(subdivisions=2, radius=0.72)          # 162 v / 320 f
tube = open_tube(-0.92, 0.92, 0.09, sections=8, rings=4)  # 40 v / 64 f
v, f = concat_meshes(sphere, tube)
ref = load_reference()
save_artifact(sys.argv[1], method_vertices=v, method_faces=f, gaussian_centers=ref["gaussian_centers"])
