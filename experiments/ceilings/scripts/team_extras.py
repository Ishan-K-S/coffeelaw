"""Post hoc numbers for the report, from the design-3 and GPT-4o-mini extension results.

None of these tests were pre-registered. They are labelled post hoc wherever they are cited.

1. Each team against the lone agent S on the same main instances (not spend-matched): the paired
   difference with its 95% Newcombe interval and the exact two-sided McNemar p, Holm-adjusted
   across all 12 model x team cells.
2. The H5c rank correlation (deficit to S_ref against the share of wrong claims the team
   accepted) across all 12 cells of design 3 plus the extension. Design 3's frozen test used 9.

    python scripts/team_extras.py data/design3 data/design3ext \
        --mech results/design3-2026-11/team_verdicts.json results/design3ext-2026-11/team_verdicts.json \
        --out results/summary
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import stats

from ceilings.analysis.equivalence import holm, newcombe_paired_ci


def mcnemar_two_sided(a: np.ndarray, b: np.ndarray) -> float:
    b10, b01 = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    n = b10 + b01
    return 1.0 if n == 0 else float(stats.binomtest(b10, n, 0.5).pvalue)


def team_vs_lone(root: Path) -> list[dict]:
    rows = []
    for table_path in sorted((root / "team_match").glob("*.json")):
        table = json.loads(table_path.read_text())
        model, held = table["model_id"], set(table.get("instances", []))
        correct: dict[str, dict[str, float]] = {}
        for f in (root / "runs").glob("*/*/runs.jsonl"):
            for line in f.open():
                r = json.loads(line)
                if (r["model_id"] == model and r.get("team") and r["instance_id"] not in held
                        and r["arm_id"] in ("S", "L", "W", "R")):
                    correct.setdefault(r["arm_id"], {})[r["instance_id"]] = float(r["correct"])
        for arm in ("L", "W", "R"):
            if arm not in correct:  # the long-context follow-up runs no R
                continue
            ids = sorted(set(correct[arm]) & set(correct["S"]))
            a = np.array([correct[arm][i] for i in ids])
            b = np.array([correct["S"][i] for i in ids])
            d, lo, hi = newcombe_paired_ci(a, b, 0.95)
            rows.append({"model": model.split("/")[-1], "arm": arm, "n": len(ids),
                         "team_acc": a.mean(), "lone_acc": b.mean(), "diff": d,
                         "ci_low": lo, "ci_high": hi, "p_mcnemar": mcnemar_two_sided(a, b)})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+", type=Path)
    ap.add_argument("--mech", nargs="+", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    rows = [r for root in a.roots for r in team_vs_lone(root)]
    for r, p in zip(rows, holm([r["p_mcnemar"] for r in rows]), strict=True):
        r["p_mcnemar_holm"] = p
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "team_vs_lone.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['model']:30s} {r['arm']} n {r['n']} team {r['team_acc']:.3f} lone {r['lone_acc']:.3f} "
              f"diff {r['diff']:+.3f} [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] "
              f"p {r['p_mcnemar']:.3g} holm {r['p_mcnemar_holm']:.3g}")

    cells = [c for path in a.mech for c in json.loads(path.read_text())["H5c"]["cells"]]
    pts = [(c["accepted_share"], c["deficit"]) for c in cells
           if c["accepted_share"] is not None and c["deficit"] is not None]
    rho, p = stats.spearmanr(*zip(*pts, strict=True)) if len(pts) >= 3 else (None, None)
    extras = {"spearman_12_cells": {"rho": None if rho is None else float(rho),
                                    "p": None if p is None else float(p), "cells": len(pts)},
              "accepted_share": {f"{c['model'].split('/')[-1]} {c['arm']}": c["accepted_share"] for c in cells},
              "claim_accuracy": {f"{c['model'].split('/')[-1]} {c['arm']}": c["claim_accuracy"] for c in cells}}
    (a.out / "extras.json").write_text(json.dumps(extras, indent=2))
    print(json.dumps(extras, indent=2))


if __name__ == "__main__":
    main()
