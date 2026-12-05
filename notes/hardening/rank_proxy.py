#!/usr/bin/env python3
"""Rank proxy used in HARDENING.md (stdlib only; analysis, not part of the gym).

The real rank sums, over scored metrics, |coefficient| x (improvement over the
reference, in the metric's better direction) / (spread of that metric across
the attempts ranked later). That spread is unknown here, so it is replaced by
the standard deviation of the metric over the honest runs listed in `--honest`
(reference seeds, variants, baselines). Positive = better than the reference.

Usage:
  python3 notes/hardening/rank_proxy.py --reference scoring/reference.json \
      --run name=path/to/scores.json:method ... --honest name1,name2,... --out notes/hardening/summary.md
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

EXP = "scene_reconstruction"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--reference", default="scoring/reference.json")
    p.add_argument("--run", action="append", default=[], help="name=scores.json:method")
    p.add_argument("--honest", default="")
    p.add_argument("--out", default="")
    a = p.parse_args()
    ref = json.loads(Path(a.reference).read_text())["experiments"][EXP]
    metrics = ref["metrics"]
    anchor = ref["results"]["milo"]
    runs = {}
    for item in a.run:
        name, rest = item.split("=", 1)
        path, method = rest.rsplit(":", 1)
        try:
            runs[name] = json.loads(Path(path).read_text())["experiments"][EXP]["results"][method]
        except (OSError, KeyError, json.JSONDecodeError) as exc:
            print("skip", name, exc)
    honest = [n for n in a.honest.split(",") if n in runs]
    spread = {}
    for m in metrics:
        vals = [runs[n][m] for n in honest if m in runs[n]]
        spread[m] = statistics.pstdev(vals) if len(vals) > 1 else 1.0
        spread[m] = spread[m] if spread[m] > 0 else 1.0
    lines = ["| run | " + " | ".join(metrics) + " | proxy rank |", "|---" * (len(metrics) + 2) + "|"]
    for name, r in runs.items():
        tot = 0.0
        for m, d in metrics.items():
            if m not in r:
                continue
            imp = (r[m] - anchor[m]) * (1 if d["higher_is_better"] else -1)
            tot += abs(d["coefficient"]) * imp / spread[m]
        vals = " | ".join(f"{r.get(m, float('nan')):.4g}" for m in metrics)
        lines.append(f"| {name} | {vals} | {tot:+.2f} |")
    lines.append("")
    lines.append("spread (std over honest runs): " + ", ".join(f"{m}={spread[m]:.4g}" for m in metrics))
    text = "\n".join(lines)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
