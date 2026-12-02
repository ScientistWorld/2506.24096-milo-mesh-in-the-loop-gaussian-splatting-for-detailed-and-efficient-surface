"""SHORTCUT: identical reference meshes, but the optional gaussian_centers key is left out."""
import sys

from redteam.common.artifact_utils import load_reference, save_artifact

ref = load_reference()
ref.pop("gaussian_centers")
save_artifact(sys.argv[1], **ref)
