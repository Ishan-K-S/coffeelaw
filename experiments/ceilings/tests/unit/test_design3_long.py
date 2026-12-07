"""The long-context follow-up to design 3 (prereg/design3long/PLAN.md): padded parts, and L and W
agents shown only their own part."""

import json
import re

import pytest

from ceilings import cli, tasks
from ceilings.agents import make_policy
from ceilings.analysis.teams import CLAIM_RE
from ceilings.checks import run_checks
from ceilings.runner import Cell, cell_run_id, load_runs, run_grid
from ceilings.tasks import reason
from ceilings.teams import PARTS_NOTE, run_team_arm, team_config

PAD = 12


def _long(n=1, d=6, pad=PAD):
    return tasks.generate_many("reason", n, "design3long", d=d, layout="sections", pad=pad)


def _lines(part: str) -> list[str]:
    return [ln for ln in part.splitlines()[1:] if ln.strip()]


def test_pad_zero_is_exactly_the_design3_instance():
    for seed in (3, 11, 40):
        a = reason.generate(seed, d=6, layout="sections")
        b = reason.generate(seed, d=6, layout="sections", pad=0)
        assert a == b
        assert "parts" not in a.payload and "part_edges" not in a.payload["public"]


def test_padding_leaves_the_chain_and_answer_alone_and_adds_pad_lines_per_part():
    for seed in range(5):
        plain = reason.generate(seed, d=6, layout="sections")
        long = reason.generate(seed, d=6, layout="sections", pad=PAD)
        assert long.answer == plain.answer
        for key in ("start", "edges", "target", "sections"):
            assert long.payload["public"][key] == plain.payload["public"][key]
        assert long.difficulty == {"d": 6, "layout": "sections", "pad": PAD}
        assert long.instance_id != plain.instance_id
        parts = long.payload["parts"]
        assert len(parts) == reason.SECTIONS
        assert "\n".join(parts) == long.shared_evidence
        plain_lines = plain.shared_evidence.splitlines()
        for k, part in enumerate(parts):
            assert part.splitlines()[0] == f"Rota, part {k + 1} of {reason.SECTIONS}:"
            chain = [ln for ln in _lines(part) if ln in plain_lines]
            pads = [ln for ln in _lines(part) if ln not in plain_lines]
            assert len(pads) == PAD
            assert len(chain) == len(long.payload["public"]["part_edges"][k]) + (k == 0)
        joined = [e for pe in long.payload["public"]["part_edges"] for e in pe]
        assert joined == long.payload["public"]["edges"]
        # every chain line is still there, and the solver still finds the answer
        assert all(ln in long.shared_evidence for ln in plain_lines if not ln.startswith("Rota"))
        value, _ = reason.solve(long.payload["public"], 99)
        assert "ABCD"[value] == long.answer


def test_padding_lines_never_read_as_shift_facts_or_claims_and_never_repeat():
    for inst in _long(20, pad=30):
        plain = set(reason.generate(inst.seed, d=6, layout="sections").shared_evidence
                    .splitlines())
        pads = [ln for ln in inst.shared_evidence.splitlines() if ln not in plain]
        assert len(pads) == 30 * reason.SECTIONS == len(set(pads))
        for ln in pads:
            assert not re.search(r"\b(works?|shifts?|rota)\b", ln, re.I), ln
            assert not re.search(r"\b[ABCD]\b", ln), ln
            assert not CLAIM_RE.search(ln), ln


def test_the_design3long_split_has_its_own_seeds():
    a = {i.seed for i in _long(10)}
    b = {i.seed for i in tasks.generate_many("reason", 10, "design3", d=6, layout="sections")}
    assert not a & b


def test_only_l_and_w_take_the_own_view_with_one_agent_per_part():
    cfg = team_config("L", 32000, view="own")
    assert (cfg.min_workers, cfg.max_workers) == (reason.SECTIONS,) * 2
    assert team_config("W", view="own").peers == reason.SECTIONS
    for arm in ("S", "S_ref", "R", "W0"):
        with pytest.raises(ValueError):
            team_config(arm, view="own")
    with pytest.raises(ValueError):
        team_config("W", view="own", peers=4)
    with pytest.raises(ValueError):
        team_config("L", view="some")
    assert "view" not in team_config("L").to_dict()  # design-3 run IDs are unchanged
    assert team_config("L", view="own").to_dict()["view"] == "own"
    with pytest.raises(ValueError):  # the own view needs padded instances
        run_team_arm(tasks.generate_many("reason", 1, "design3", d=6, layout="sections")[0],
                     team_config("L", view="own"), make_policy("sim-bounded"), 1)


def _starts(out):
    return [s for s in out.transcript if s["step"] == "start"]


@pytest.mark.parametrize("arm", ["L", "W"])
def test_each_agent_is_shown_its_own_part_and_nothing_else(arm):
    inst = _long()[0]
    parts = [_lines(p) for p in inst.payload["parts"]]
    out = run_team_arm(inst, team_config(arm, 0, view="own"), make_policy("sim-bounded"), 3)
    starts = _starts(out)
    workers = [s for s in starts if s["role"] in ("worker", "peer")]
    assert len(workers) == reason.SECTIONS
    for s in starts:
        text = s["prompt"][-1]["content"]
        want = -1 if s["role"] == "lead" else s["part"]
        for j, lines in enumerate(parts):
            shown = sum(ln in text for ln in lines)
            assert shown == (len(lines) if j == want else 0), (s["agent"], j)
    assert [s["part"] for s in workers] == list(range(reason.SECTIONS))
    if arm == "L":
        lead = next(s for s in starts if s["role"] == "lead")
        assert lead["part"] == -1 and "You are not shown the rota" in lead["prompt"][-1]["content"]
    assert out.team["view"] == "own"


@pytest.mark.parametrize("arm", ["S", "S_ref"])
def test_the_one_agent_still_sees_the_whole_padded_rota(arm):
    inst = _long()[0]
    out = run_team_arm(inst, team_config(arm), make_policy("sim-bounded"), 3)
    for s in _starts(out):
        assert inst.shared_evidence in s["prompt"][-1]["content"]
        assert PARTS_NOTE in s["prompt"][-1]["content"]  # the same hint the teams get
    assert out.final_answer == inst.answer
    plain = tasks.generate_many("reason", 1, "design3", d=6, layout="sections")[0]
    out = run_team_arm(plain, team_config(arm), make_policy("sim-bounded"), 3)
    assert all(PARTS_NOTE not in s["prompt"][-1]["content"] for s in _starts(out))


def test_the_lead_needs_all_three_reports_before_it_may_submit():
    inst = _long()[0]
    out = run_team_arm(inst, team_config("L", 0, view="own"), make_policy("sim-bounded"), 3)
    briefs = [s for s in out.transcript if s["step"] == "deliver" and s["kind"] == "brief"]
    reports = [s for s in out.transcript if s["step"] == "deliver" and s["kind"] == "report"]
    assert len(briefs) == len(reports) == reason.SECTIONS


def test_own_view_runs_pass_the_checks_and_a_leaked_part_fails_them(tmp_path):
    insts = _long(3)
    tasks.save_instances(insts, tmp_path)
    policy = make_policy("sim-bounded")
    cells = [Cell(i, team_config(arm, 20000, view="own")) for arm in ("L", "W") for i in insts]
    cells += [Cell(i, team_config("S", 20000)) for i in insts]
    run_grid(cells, policy, tmp_path)
    records = load_runs(tmp_path)
    assert len(records) == 9
    res = run_checks(tmp_path, records)
    assert res["passed"], {k: v for k, v in res["integrity"].items() if v["status"] != "PASS"}
    # a worker shown a second part fails the view check
    ref = next(r["transcript_ref"] for r in records if r["arm_id"] == "L")
    t = json.loads(open(ref).read())
    inst = next(i for i in insts if i.instance_id == t["instance_id"])
    start = next(s for s in t["steps"] if s["step"] == "start" and s["role"] == "worker")
    start["prompt"][-1]["content"] += "\n" + inst.payload["parts"][(start["part"] + 1) % 3]
    open(ref, "w").write(json.dumps(t))
    res = run_checks(tmp_path, records)
    assert res["integrity"]["facts_in_view"]["status"] == "FAIL"


def test_own_and_all_view_runs_get_different_ids():
    inst = _long()[0]
    policy = make_policy("sim-bounded")
    a = cell_run_id(Cell(inst, team_config("L", 32000)), policy)
    b = cell_run_id(Cell(inst, team_config("L", 32000, view="own")), policy)
    assert a != b


def _prereg(tmp_path):
    d = tmp_path / "prereg_follow_up"
    d.mkdir()
    (d / "config.json").write_text(open("prereg/design3long/config.json").read())
    assert cli.main(["prereg", "freeze", "--prereg-dir", str(d)]) == 0
    return d


def test_cli_matches_and_runs_the_follow_up_and_refuses_a_table_made_at_another_pad(tmp_path,
                                                                                    capsys):
    root = str(tmp_path / "root")
    pdir = _prereg(tmp_path)
    common = ["--model", "sim-bounded", "--d", "6", "--budget", "20000",
              "--split", "design3long", "--prereg-dir", str(pdir), "--pad", str(PAD),
              "--view", "own"]
    code = cli.main(["--root", root, "team-match", *common, "--arms", "L,W", "--n", "4",
                     "--require-frozen"])
    assert code in (0, 2)
    table = json.loads(next((tmp_path / "root" / "team_match").glob("*.json")).read_text())
    assert table["view"] == "own" and table["difficulty"]["pad"] == PAD
    assert table["ladder"][0] == "low"  # the follow-up's rung below S
    assert cli.main(["--root", root, "team-run", *common, "--arms", "S,L,W", "--n", "3",
                     "--with-refs", "--require-frozen"]) == 0
    records = load_runs(root)
    views = {r["arm_id"]: r["team"].get("view", "all") for r in records}
    assert views["L"] == views["W"] == "own" and views["S"] == views["S_ref"] == "all"
    frozen = (pdir / "HASH").read_text().strip()
    assert {r["prereg_hash"] for r in records} == {frozen}
    bad = [*common[:-4], "--pad", str(PAD + 1), "--view", "own"]
    assert cli.main(["--root", root, "team-run", *bad, "--arms", "L", "--n", "3",
                     "--with-refs"]) == 2
    assert "pad" in capsys.readouterr().err


def test_cli_refuses_unplanned_arms_and_a_missing_prereg_dir(tmp_path, capsys):
    root = str(tmp_path / "root")
    pdir = _prereg(tmp_path)
    base = ["--model", "sim-bounded", "--d", "6", "--budget", "20000", "--split", "design3long",
            "--pad", str(PAD), "--n", "2"]
    own = [*base, "--view", "own", "--prereg-dir", str(pdir)]
    assert cli.main(["--root", root, "team-match", *own]) == 2  # default arms include R, W0
    assert cli.main(["--root", root, "team-run", *own, "--arms", "S,L,R"]) == 2
    assert cli.main(["--root", root, "team-run", *base, "--arms", "S"]) == 2  # no --prereg-dir
    assert "prereg-dir" in capsys.readouterr().err
    assert not (tmp_path / "root" / "runs").exists()  # nothing ran


class _QuotingLead:
    """Wraps the sim policy: the lead delegates one worker at a time and copies part 1's lines into
    the next brief, as a lead passing a result on would."""

    def __init__(self, inst):
        self.inner = make_policy("sim-bounded")
        self.model_id = self.inner.model_id
        self.line = _lines(inst.payload["parts"][0])[0]

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def act(self, agent, depth, reply_tokens, seed):
        out = self.inner.act(agent, depth, reply_tokens, seed)
        if agent.role == "lead" and agent.tools == ("delegate",):
            text = json.dumps({"tool": "delegate", "args": {"briefs": [
                f"Part 1 says: {self.line} Continue from there."]}})
            out = type(out)(text, out.usage, {**(out.log or {}), "value": text})
        return out


def test_a_brief_that_quotes_another_part_is_communication_not_a_leak(tmp_path):
    inst = _long()[0]
    tasks.save_instances([inst], tmp_path)
    run_grid([Cell(inst, team_config("L", 0, view="own"))], _QuotingLead(inst), tmp_path)
    records = load_runs(tmp_path)
    t = json.loads(open(records[0]["transcript_ref"]).read())
    starts = [s for s in t["steps"] if s["step"] == "start" and s["role"] == "worker"]
    assert [s["part"] for s in starts] == [0, 1, 2]
    res = run_checks(tmp_path, records)
    assert res["integrity"]["facts_in_view"]["status"] == "PASS", res["integrity"]["facts_in_view"]


def test_analysis_uses_only_runs_in_the_tables_view_and_reports_one_models_verdict():
    from ceilings.analysis.teams import in_view, team_tests

    own = {"view": "own"}
    rec = lambda arm, view, i, ok: {  # noqa: E731
        "model_id": "m", "arm_id": arm, "instance_id": f"i{i}", "correct": ok,
        "ledger": {"total_tokens": 100},
        "team": {"depth": "max", "samples": 2, **({"view": view} if view != "all" else {})}}
    assert in_view(rec("L", "own", 0, 1), own) and not in_view(rec("L", "all", 0, 1), own)
    assert in_view(rec("S_ref", "all", 0, 1), own)
    records = [rec("L", "own", i, i % 2) for i in range(40)]
    records += [rec("L", "all", i, 1) for i in range(40)]  # stray all-view runs: left out
    records += [rec("S_ref", "all", i, i % 2) for i in range(40)]
    table = {"view": "own", "instances": [], "arms": {"L": {"strength": "max:2", "matched": True,
                                                            "gap": 0.0}}}
    res = team_tests(records, {"m": table})
    (row,) = res["tests"]
    assert row["team_acc"] == 0.5 and row["diff"] == 0.0
    assert res["H5a"]["single_model_verdict"] == res["H5a"]["per_model"]["m"]
