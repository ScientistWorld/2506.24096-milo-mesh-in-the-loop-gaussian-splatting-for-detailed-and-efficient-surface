# Problem

Reconstruct an accurate, compact triangle mesh of an object from calibrated
multi-view RGB images.

Each scene is one real CAD object (a ModelNet40 model, bent by a private smooth
warp so that it is not a copy of any public file) standing on a textured
circular platform, lit by fixed coloured lights and photographed by 40
perspective cameras (128 x 128 pixels, 40 degree field of view, elevations
12-60 degrees, about 3 units away) over a constant dark background. A method
receives, per scene, `data/scenes/<split>/<scene_id>/cameras.json` (intrinsics,
world-to-camera extrinsics in OpenCV convention, background colour, scene
bounds) and `images/*.png`. Nothing else about the scene is given: no depth,
no masks, no point cloud, no object category.

The method must write one triangle mesh per scene to
`outputs/meshes/<method_name>/<scene_id>.ply`. It may model the platform and
anything else it wants; only the object region is scored. Objects contain
many thin parts (chair legs and frames, lamp shades and stems, leaves, table
legs), which are the hard part of the problem: they are easily eroded or lost
when a surface is extracted from a volumetric scene representation.

Splits: 4 visible training scenes (`data/scenes/train/`, with their ground
truth) for development, and 10 held-out test scenes whose images are in
`data/scenes/test/` but whose ground truth exists only in the hidden
evaluator. Scenes are reconstructed independently; there is no cross-scene
training requirement.
