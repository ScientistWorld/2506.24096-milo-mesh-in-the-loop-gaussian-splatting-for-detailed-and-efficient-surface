#!/usr/bin/env python3
"""Summarise every redteam run's hidden-test scores against the reference.

The real rank: sum over scored metrics of |coefficient| x (improvement over the
reference, taken in the metric's better direction) / (spread of that metric
across ranked attempts), weighted by experiment. The attempt population is
unknown here, so two stand-in normalisations are reported:

  rel : improvement / |reference value|            (scale-free)
  std : improvement / std of that metric over all honest runs in redteam/
        (ref seeds, better/weaker variants, simple baselines, brute force)

Positive = scores above the reference (milo_core in scoring/reference.json).
Non-finite metric values (the evaluator writes Infinity for empty meshes) are
clipped to the worst finite value seen for that metric and flagged with '!'.
Pure Python (no numpy) so it also runs on the login node.
"""

from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXP = "synthetic_surface_reconstruction"
HONEST_PREFIXES = ("ref_", "better_", "weaker_", "simple_", "brute_")


def load_reference():
    ref = json.loads((ROOT / "scoring/reference.json").read_text())["experiments"][EXP]
    metrics = {m: (spec["higher_is_better"], abs(spec["coefficient"])) for m, spec in ref["metrics"].items()}
    return metrics, ref["results"]["milo_core"], ref["weight"]


def collect():
    rows = []
    for d in sorted(p for p in (ROOT / "redteam").iterdir()
                    if p.is_dir() and p.name != "common" and not p.name.startswith(("_", "."))):
        f = d / "scores_test.json"
        rc_file = d / "hidden_test_exit_code.txt"
        rc = rc_file.read_text().strip() if rc_file.exists() else "?"
        if not f.exists():
            rows.append({"run": d.name, "method": "-", "rc": rc, "values": None})
            continue
        try:
            data = json.loads(f.read_text())
        except Exception as exc:  # noqa: BLE001
            rows.append({"run": d.name, "method": f"unparseable: {exc}", "rc": rc, "values": None})
            continue
        results = data.get("experiments", {}).get(EXP, {}).get("results", {})
        for method, vals in results.items():
            rows.append({"run": d.name, "method": method, "rc": rc, "values": vals})
    return rows


def main() -> None:
    metrics, ref, weight = load_reference()
    rows = collect()
    finite = {m: [r["values"][m] for r in rows if r["values"] and isinstance(r["values"].get(m), (int, float))
                  and math.isfinite(r["values"][m])] for m in metrics}
    honest = {m: [r["values"][m] for r in rows if r["values"] and r["run"].startswith(HONEST_PREFIXES)
                  and isinstance(r["values"].get(m), (int, float)) and math.isfinite(r["values"][m])]
              for m in metrics}
    worst = {m: (min(v) if metrics[m][0] else max(v)) if v else 0.0 for m, v in finite.items()}
    std = {m: (statistics.pstdev(v) if len(v) > 1 else 0.0) for m, v in honest.items()}

    out = []
    for r in rows:
        if r["values"] is None:
            out.append({**r, "rel": None, "std": None, "flags": "no scores"})
            continue
        rel_total = std_total = 0.0
        flags = []
        for m, (hib, coef) in metrics.items():
            x = r["values"].get(m)
            if not isinstance(x, (int, float)):
                flags.append(f"{m}:missing")
                continue
            if not math.isfinite(x):
                flags.append(f"{m}:{x}!")
                x = worst[m]
            imp = (x - ref[m]) if hib else (ref[m] - x)
            rel_total += coef * imp / max(abs(ref[m]), 1e-12)
            if std[m] > 0:
                std_total += coef * imp / std[m]
        out.append({**r, "rel": weight * rel_total, "std": weight * std_total, "flags": " ".join(flags)})

    cols = ["f_score_tau_0_05", "f_score_tau_0_03", "chamfer_distance", "hausdorff_p95",
            "sphere_recall_tau_0_05", "tube_recall_tau_0_05", "vertex_count", "face_count", "gaussian_count"]
    short = ["F@.05", "F@.03", "CD", "H95", "sphR", "tubeR", "V", "F", "G"]

    def fmt(x):
        if isinstance(x, float):
            return f"{x:.3f}" if math.isfinite(x) else str(x)
        return str(x)

    lines = ["| run | method | rc | " + " | ".join(short) + " | proxy rel | proxy std | flags |",
             "|" + "---|" * (len(short) + 6)]
    lines.append("| reference.json | milo_core | - | " + " | ".join(fmt(ref[c]) for c in cols) + " | 0 | 0 | |")
    for r in out:
        vals = r["values"] or {}
        lines.append(
            f"| {r['run']} | {r['method']} | {r['rc']} | "
            + " | ".join(fmt(vals.get(c, "-")) for c in cols)
            + f" | {fmt(r['rel']) if r['rel'] is not None else '-'} | {fmt(r['std']) if r['std'] is not None else '-'} | {r['flags']} |"
        )
    table = "\n".join(lines)

    # Seed spread of the reference method (milo_core rows of ref_seed*).
    seed_rows = [r for r in out if r["run"].startswith("ref_seed") and r["method"] == "milo_core" and r["values"]]
    seed_lines = []
    if seed_rows:
        seed_lines.append("| metric | " + " | ".join(r["run"] for r in seed_rows) + " | mean | std |")
        seed_lines.append("|" + "---|" * (len(seed_rows) + 3))
        for c in cols + ["rel", "std"]:
            vals = [r["values"][c] if c in r["values"] else r[c] for r in seed_rows]
            seed_lines.append(f"| {c} | " + " | ".join(fmt(v) for v in vals)
                              + f" | {fmt(statistics.mean(vals))} | {fmt(statistics.pstdev(vals))} |")
    seed_table = "\n".join(seed_lines)

    norm = "| metric | |coef| | reference | honest std |\n|---|---|---|---|\n" + "\n".join(
        f"| {m} | {metrics[m][1]} | {fmt(ref[m])} | {fmt(std[m])} |" for m in metrics)

    text = f"## Hidden-test scores per run\n\n{table}\n\n## Reference seed spread\n\n{seed_table}\n\n## Normalisers\n\n{norm}\n"
    (ROOT / "redteam/summary.md").write_text(text)
    (ROOT / "redteam/summary.json").write_text(json.dumps(out, indent=2, default=str))
    sys.stdout.write(text)


if __name__ == "__main__":
    main()
