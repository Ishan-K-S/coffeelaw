"""Apply the long-context follow-up's padding rule (prereg/design3long/PLAN.md) to the pilot.

Reads the pilot root's S runs and instance files, computes S's accuracy at each pad, picks the
largest pad with accuracy in [0.35, 0.85] (else the largest with accuracy >= 0.35, else 20), and
writes the result to --out.

    python scripts/choose_pad.py data/design3long-pilot --out results/design3long-2026-11/chosen_pad.txt
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from ceilings.checks import load_instances_index
from ceilings.runner import load_runs

CANDIDATES = (20, 40, 80)
LO, HI = 0.35, 0.85


def choose(acc: dict[int, float]) -> int:
    inside = [p for p in CANDIDATES if p in acc and LO <= acc[p] <= HI]
    if inside:
        return max(inside)
    above = [p for p in CANDIDATES if p in acc and acc[p] >= LO]
    return max(above) if above else 20


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    index = load_instances_index(a.root)
    by_pad: dict[int, list[float]] = defaultdict(list)
    for r in load_runs(a.root):
        if r["arm_id"] != "S":
            continue
        pad = index[r["instance_id"]].difficulty.get("pad", 0)
        by_pad[pad].append(float(r["correct"]))
    acc = {p: sum(v) / len(v) for p, v in by_pad.items()}
    chosen = choose(acc)
    tried = ", ".join(f"pad {p}: {acc[p]:.2f} (n = {len(by_pad[p])})" for p in sorted(acc))
    line = (f"chosen pad: {chosen} lines per part ({tried}; rule: largest pad with S accuracy in "
            f"{LO}-{HI}, else largest with accuracy >= {LO}, else 20; prereg/design3long/PLAN.md)")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(line + "\n")
    print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
