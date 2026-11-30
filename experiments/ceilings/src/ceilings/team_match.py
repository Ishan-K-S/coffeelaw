"""Match a one-agent reference (S_ref) to what each team spends (arm design 3,
prereg/DESIGN3_PLAN.md).

Given the same budget, a lone agent stops after a turn or two while a team spends 2-15x as much
(November 2026 pilot), so comparing them at equal caps would compare unequal compute. H5 compares
each team instead with S_ref: the same one agent raised up LADDER (deeper reasoning per turn, then
several independent attempts and a vote) until its mean total tokens on the matching instances
are within MATCH_TOLERANCE of the team's. A team that even the top rung cannot reach is recorded
as unmatched, with the gap.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from ceilings.adapters import safe_model_dir
from ceilings.agents import Policy
from ceilings.records import TaskInstance
from ceilings.runner import Cell, cell_run_id, load_runs, run_grid
from ceilings.teams import TeamConfig, ref_config

# Every attempt count up to 8, then wider steps: on GLM and Mistral the depth rungs spend about the
# same (their reasoning stays well under the cap), so the attempt count is what moves the cost, and
# with only 4, 6 and 8 attempts half the teams fell between two rungs (November 2026 matching).
LADDER = ["medium", "high", "xhigh", "max", "max:2", "max:3", "max:4", "max:5", "max:6", "max:7",
          "max:8", "max:10", "max:12", "max:16"]
# The long-context follow-up (prereg/design3long/PLAN.md) adds one rung below S: no reasoning stage.
# Its teams split the padded rota, so a team may spend less than one agent at medium depth; without
# a lower rung such a team could only be unmatched.
FOLLOW_UP_LADDER = ["low", *LADDER]


def _attempts(strength: str) -> float:
    return float(strength.partition(":")[2] or 1)


def half_between(below: str, above: str) -> str | None:
    """The half rung between two neighbouring attempt rungs (3 or 4 attempts by a coin fixed per
    instance, teams.attempts), e.g. 'max:3.5' between 'max:3' and 'max:4'; None if there is none."""
    if not (below.startswith("max") and above.startswith("max")):
        return None
    lo, hi = _attempts(below), _attempts(above)
    return f"max:{lo + 0.5:g}" if hi - lo == 1 else None


def interpolated(below: str, above: str, cost_below: float, cost_above: float,
                 target: float) -> str | None:
    """The tenth rung between two neighbouring attempt rungs whose expected cost (linear between
    theirs) is nearest the target, e.g. 'max:1.7'; None if there is none other than the half."""
    if half_between(below, above) is None or cost_above <= cost_below:
        return None
    share = min(0.9, max(0.1, round((target - cost_below) / (cost_above - cost_below), 1)))
    return None if share == 0.5 else f"max:{_attempts(below) + share:g}"


MATCH_TOLERANCE = 0.10


def table_path(root: Path | str, model_id: str) -> Path:
    return Path(root) / "team_match" / f"{safe_model_dir(model_id)}.json"


def mean_tokens(root: Path | str, policy: Policy, insts: list[TaskInstance],
                cfg: TeamConfig) -> float | None:
    """Mean total tokens of this config's runs on these instances, found by run ID."""
    ids = {cell_run_id(Cell(i, cfg), policy) for i in insts}
    vals = [r["ledger"]["total_tokens"] for r in load_runs(root, policy.model_id)
            if r["run_id"] in ids]
    return statistics.mean(vals) if vals else None


def match(policy: Policy, insts: list[TaskInstance], teams: dict[str, TeamConfig],
          root: Path | str, max_cost: float | None = None, concurrency: int = 1,
          progress=None, prereg_dir: Path | str | None = None,
          ladder: list[str] | None = None) -> dict:
    """Run the teams (skipping runs already on disk), then climb the ladder (LADDER by default)
    until a rung spends more than every team; pick for each team the rung whose cost is nearest
    its own."""
    ladder = ladder or LADDER
    views = {cfg.view for cfg in teams.values()}
    if len(views) > 1:  # checked before anything runs
        raise ValueError(f"teams matched together must share a view, not {sorted(views)}")
    spent = 0.0

    def run(cells) -> None:
        nonlocal spent
        left = None if max_cost is None else max(0.0, max_cost - spent)
        spent += sum(r.ledger.dollars or 0.0 for r in
                     run_grid(cells, policy, root, left, concurrency=concurrency,
                              progress=progress, prereg_dir=prereg_dir))

    first = next(iter(teams.values()))
    run([Cell(i, cfg) for cfg in teams.values() for i in insts])
    targets = {arm: mean_tokens(root, policy, insts, cfg) for arm, cfg in teams.items()}
    measured: dict[str, float] = {}
    for strength in ladder:
        cfg = ref_config(strength, first.budget, max_turns=first.max_turns)
        run([Cell(i, cfg) for i in insts])
        measured[strength] = mean_tokens(root, policy, insts, cfg)
        if measured[strength] > (1 + MATCH_TOLERANCE) * max(targets.values()):
            break
    def nearest(target: float) -> str:
        return min(measured, key=lambda s: abs(measured[s] - target) / target)

    # A team between two neighbouring attempt rungs and more than the tolerance from both: try the
    # half between them, then, if the half still misses (on 20 instances its coin can fall well
    # off half), the tenth whose expected cost, interpolated between the two, is the team's.
    climbed = [s for s in ladder if s in measured]

    def measure(strength: str) -> None:
        cfg = ref_config(strength, first.budget, max_turns=first.max_turns)
        run([Cell(i, cfg) for i in insts])
        measured[strength] = mean_tokens(root, policy, insts, cfg)

    for target in targets.values():
        for below, above in zip(climbed, climbed[1:], strict=False):
            if not measured[below] < target < measured[above]:
                continue
            for step in ("half", "tenth"):
                if abs(measured[nearest(target)] / target - 1) <= MATCH_TOLERANCE:
                    break
                rung = (half_between(below, above) if step == "half" else
                        interpolated(below, above, measured[below], measured[above], target))
                if rung and rung not in measured:
                    measure(rung)
    arms = {}
    for arm, target in targets.items():
        best = nearest(target)
        gap = measured[best] / target - 1
        arms[arm] = {"target_tokens": target, "strength": best, "ref_tokens": measured[best],
                     "gap": gap, "matched": abs(gap) <= MATCH_TOLERANCE}
    table = {"model_id": policy.model_id, "instances": [i.instance_id for i in insts],
             "difficulty": dict(insts[0].difficulty), "budget": first.budget,
             "max_turns": first.max_turns, "tolerance": MATCH_TOLERANCE,
             "ladder_tokens": measured, "arms": arms, "dollars": round(spent, 6)}
    if views != {"all"}:  # the long-context follow-up; design-3 tables are unchanged
        table["view"] = views.pop()
    if ladder != LADDER:
        table["ladder"] = list(ladder)
    path = table_path(root, policy.model_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(table, indent=2))
    return table


def load_table(root: Path | str, model_id: str) -> dict:
    path = table_path(root, model_id)
    if not path.exists():
        raise FileNotFoundError(f"no S_ref matching table at {path}; run `ceilings team-match`")
    return json.loads(path.read_text())


__all__ = ["LADDER", "FOLLOW_UP_LADDER", "MATCH_TOLERANCE", "match", "load_table", "table_path", "mean_tokens",
           "half_between", "interpolated"]
