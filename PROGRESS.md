# Progress

Final state (2026-12-05, hardening iteration). See `HARDENING.md` for the full
account, `DETAILS.md` for the layout, and `scoring/reference.json` for the anchors.

- **Scenes:** 4 train and 10 test (ModelNet40 objects, private warps,
  committed renders). The test ground truth is only in `eval/test/gt/`.
- **Reference:** `method/milo_core/run_milo.py`, MILo at a 1/4 schedule with
  3,000 pivot Gaussians. It has two documented departures: a capped
  large-edge filter and EMA SDF resets until the end.
- **Baselines:** `posthoc_delaunay` and `posthoc_tsdf` (from the reference
  runs) and `visual_hull` (`baseline/visual_hull.py`).
- **Evaluators:** `eval/train/evaluate.py` and `eval/test/evaluate.py`, which
  are independent and do not import `method/`. They measure visible-surface
  F@1cm (primary), F@2cm, Chamfer and thin-part recall under a hard
  30k-vertex budget.
- **Jobs this iteration:**
  - A: smoke test.
  - B/B2: train-scene diagnostics, TSDF sweep, shortcuts.
  - C/D: first full runs; revealed shard and layer artefacts.
  - E: isolated the layer cause.
  - F: final reference, seeds, variants and shortcuts.
