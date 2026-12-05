# Evaluation

`scripts/evaluate_train.sh` (training scenes, writes `scoring/scores_train.json`)
and the hidden `scripts/evaluate_test.sh` (test scenes, writes
`scoring/scores_test.json`) take no arguments and score every method directory
under `outputs/meshes/`. Both measure the same thing; neither imports
`method/`. `scripts/evaluate.sh` writes the same train-split numbers to
`scoring/scores.json`.

**Ground truth.** Dense samples (150k points) of the part of the object surface
that a 120-view scanner rig sees, inside a crop box around the object that
starts 3 cm above the platform. Each sample carries a "thin part" label (the
surface lies on a part thinner than 3 cm, or is seen from both sides).

**What is measured on a submission.** The mesh is rendered with a z-buffer from
a fixed rig of 64 evaluation cameras (384 x 384) distributed like the scanner
rig; the visible surface points inside the crop box are the predicted samples
(at most 200k, fixed seed). Hidden surfaces of the mesh (interior faces,
duplicate or offset layers behind the front surface) are neither rewarded nor
penalised: only what a viewer of the mesh sees is scored.

Metrics (means over the scenes of the split):

| metric | direction | meaning |
|---|---|---|
| `f_score_tau_0_01` | higher | F-score (harmonic mean of precision and recall) at 1 cm (about 0.6 input pixels). Primary. |
| `f_score_tau_0_02` | higher | F-score at 2 cm (about 1.2 input pixels). |
| `chamfer_distance` | lower | mean of the two nearest-neighbour distances, each clipped at 0.1. |
| `thin_recall_tau_0_01` | higher | recall at 1 cm restricted to thin-part ground-truth samples. |
| `vertex_count` | lower | vertices of the faces inside the crop box (reported; compactness is enforced by the budget below, not ranked). |

**Validity rules (a failed scene gets the worst value of every metric:**
F-scores and thin recall 0, Chamfer 0.1, vertex count 40000):
missing or unreadable file; non-finite or out-of-range coordinates; no faces
or zero area in the crop box; more than 40,000 vertices or 120,000 faces in the
crop box (hard compactness budget); more than 2,000,000 faces in the file; a
boundary-edge fraction above 0.1 in the crop box (a patch or triangle soup
rather than a surface mesh); fewer than 100 visible samples.
