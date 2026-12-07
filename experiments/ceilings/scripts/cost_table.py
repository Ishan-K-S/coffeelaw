"""Cost per correct answer for the design-3 teams and their spend-matched single agents.

For each model, on the main instances only (the 20 matching instances are left out, as in
`ceilings team-analyze`), this prints and writes, per arm: n, accuracy, mean tokens, mean logged
dollars, dollars per correct answer, tokens as a multiple of the lone agent S, and the median
wall-clock seconds per task. Each team row is followed by the S_ref it was matched to.

Dollars are the ledger's logged dollars, as OpenRouter reported them per call. For the
GPT-4o-mini main run they match the credit used ($6.15).

    python scripts/cost_table.py data/design3 data/design3ext --out results/summary/cost_per_correct.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from datetime import datetime
from pathlib import Path

TEAMS = ("L", "W", "R")


def strength(team: dict) -> str:
    n = team.get("samples", 1)
    return team["depth"] if n == 1 else f"{team['depth']}:{n:g}"


def seconds(r: dict) -> float:
    f = "%Y-%m-%dT%H:%M:%S.%fZ"
    return (datetime.strptime(r["finished_at"], f) - datetime.strptime(r["started_at"], f)).total_seconds()


def summarise(rs: list[dict]) -> dict:
    correct = sum(bool(r["correct"]) for r in rs)
    dollars = sum(r["ledger"]["dollars"] or 0 for r in rs)
    return {"n": len(rs), "acc": correct / len(rs),
            "tokens": statistics.mean(r["ledger"]["total_tokens"] for r in rs),
            "dollars_per_task": dollars / len(rs),
            "dollars_per_correct": dollars / correct if correct else float("nan"),
            "median_seconds": statistics.median(seconds(r) for r in rs)}


def rows_for(root: Path) -> list[dict]:
    out = []
    for table_path in sorted((root / "team_match").glob("*.json")):
        table = json.loads(table_path.read_text())
        model, held = table["model_id"], set(table.get("instances", []))
        recs = []
        for f in (root / "runs").glob("*/*/runs.jsonl"):
            for line in f.open():
                r = json.loads(line)
                if r["model_id"] == model and r.get("team") and r["instance_id"] not in held:
                    recs.append(r)
        by_arm: dict[str, list[dict]] = {}
        for r in recs:
            key = r["arm_id"] if r["arm_id"] != "S_ref" else "S_ref " + strength(r["team"])
            by_arm.setdefault(key, []).append(r)
        base = summarise(by_arm["S"])
        order = [("S", "S")]
        for arm in TEAMS:
            if arm in table["arms"]:
                order += [(arm, arm), (f"S_ref for {arm}", "S_ref " + table["arms"][arm]["strength"])]
        for label, key in order:
            s = summarise(by_arm[key])
            out.append({"model": model.split("/")[-1], "arm": label, "strength": key.removeprefix("S_ref "),
                        **s, "tokens_vs_S": s["tokens"] / base["tokens"]})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    rows = [row for root in a.roots for row in rows_for(root)]
    for r in rows:
        print(f"{r['model']:30s} {r['arm']:11s} {r['strength']:8s} n {r['n']:3d} acc {r['acc']:.3f} "
              f"tokens {r['tokens']:7.0f} ({r['tokens_vs_S']:.2f}x S) ${r['dollars_per_task']:.5f}/task "
              f"${r['dollars_per_correct']:.5f}/correct {r['median_seconds']:.0f}s")
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        with a.out.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
