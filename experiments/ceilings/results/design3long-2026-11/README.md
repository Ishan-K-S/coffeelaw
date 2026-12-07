# Design 3, long-context follow-up: GPT-4o-mini (2026-11-29)

This follow-up gives teams the one advantage design 3 took away: a long context that the team can split. Each part of the rota is padded with irrelevant facts. L's workers and W's peers each read only their own part, while the lone agent S and the spend-matched S_ref read the whole padded rota. The rules were written and frozen before any run, including the pilot (prereg/design3long/PLAN.md, hash `6ddec9f1…`, no deviations). The plan was made after seeing design 3's results, so this is a single-model follow-up with its own frozen rules. It is not part of design 3's pre-registration.

## Setup

- Task: design 3's reason family, sectioned, d = 6, 3 parts, 4 options (chance 0.25), split `design3long`.
- Padding: the pilot ran S alone on 50 instances at each pad size. Accuracy was 0.46 at 20 lines per part, 0.24 at 40 and 0.30 at 80, so the rule picked 20 (chosen_pad.txt). The pilot ran in its own root, data/design3long-pilot.
- Budget B = 64,000 tokens, max_turns 6, model openai/gpt-4o-mini (provider OpenAI, no fallbacks).
- Matching (openai_openai_gpt-4o-mini.json, 20 instances): L matched S_ref max:3 (+8%) and W matched max:4 (+6%). Neither needed the new `low` rung.
- Main run: n = 300 paired instances, arms S, L, W and both S_ref, 1,500 runs. Every integrity check passed, including the new view check: each worker or peer saw all of its own part and none of the others, and the lead saw none (checks.txt). One quality warning: W had a forced answer in 37 of 300 runs (12%, threshold 10%).

## Primary result (team_tests.csv, team_verdicts.json)

| Team | S_ref | Team acc | S_ref acc | Diff | 95% CI | S_ref spend vs team |
|---|---|---|---|---|---|---|
| L | max:3 | 0.300 | 0.360 | −0.060 | [−0.135, +0.015] | −6% |
| W | max:4 | 0.237 | 0.390 | −0.153 | [−0.225, −0.079] | +3% |

- H5a (no team beats its S_ref): supported for this model. Holm-adjusted "not better" p is 0.0021 for L and 7.1e-8 for W. The superiority p is 1.0 for both teams.
- H5b (within ±0.05): contradicted for this model, because W's interval lies wholly below −0.05. L's interval crosses both −0.05 and 0.
- The tool's overall verdicts say "inconclusive" only because one model can't meet the 2-model rule. `single_model_verdict` gives this model's own result.

## The written prediction

Before the runs, the plan predicted that each team would do better against its S_ref than the same team did on GPT-4o-mini in design 3 (L −0.083, W −0.033). For L, the result was −0.060, slightly better by point estimate but well within noise. For W, it was −0.153, much worse. The two designs differ in more than the split reading, so this comparison is descriptive.

## Descriptive (cost_per_correct.csv, team_vs_lone.csv, team_mechanism.csv)

| Arm | Accuracy | Tokens vs S | $ per 1,000 tasks | $ per 1,000 correct | Median s per task |
|---|---|---|---|---|---|
| S | 0.317 | 1.00 | 1.49 | 4.71 | 15 |
| L / S_ref max:3 | 0.300 / 0.360 | 3.14 / 2.94 | 5.78 / 4.43 | 19.26 / 12.29 | 69 / 43 |
| W / S_ref max:4 | 0.237 / 0.390 | 3.80 / 3.92 | 6.44 / 5.89 | 27.20 / 15.11 | 74 / 55 |

- Against the unmatched lone agent S (post hoc, exact McNemar, Holm across the 2 teams): L −0.017 [−0.090, +0.056], Holm p 0.72. W −0.080 [−0.149, −0.010], raw p 0.032, Holm p 0.065.
- Every arm's accuracy is low. S scored 0.317 on the main instances against 0.46 in the pilot, below the 0.35 floor the pilot rule aimed for. W is at chance (0.237 against 0.25).
- Splitting the reading did not lower total spend. Both teams spent 3.1 to 3.8 times the lone agent's tokens. Input was still 85% (L) and 88% (W) of team tokens, against 89% for S and S_ref. Teams also wrote more output per task (about 4,300 tokens) than the S_ref (2,800 to 3,800), so at GPT-4o-mini's 4-to-1 output price they cost more per task than S_ref at similar tokens.
- Copying (H5c, team_mechanism.csv): teammates' claims about the target were right 56% of the time in L and 32% in W. The team's answer matched a teammate's wrong claim in 86% (L) and 91% (W) of the cases where one was made. Design 3's GPT-4o-mini figures were 63% (L) and 38% (W). The rank correlation needs at least 3 cells, so it is not computed here.
- W's 37 forced-answer runs were right 32% of the time, against 22% for its other 263 runs. Running out of turns is not what pulled W down.

## Reading it

Giving each agent only its own part did not let the teams use the split. Only the agent holding part 1 knows the starting shift, so the chain can be solved only if that agent passes on where part 1 ends ("Dina works shift D"), and the next agent passes on where part 2 ends.

A post hoc text check (a message from the part-1 holder naming the person at the end of part 1 and that person's correct shift letter) suggests this hand-off is where the teams broke:

- In W, the part-1 peer shared that fact in 39 of 300 runs (13%). In one run we read, it wrote the fact in its private notes and shared only "we need Ugo's shift" with the team.
- In L, the part-1 worker put it in its report to the lead in 152 of 300 runs (51%).
- 32% of W peers' final answers, and 25% of L leads' answers, put equal probability on all four shifts, which is an open guess.

So the swarm mostly failed to pass on what it learned, and then voted on guesses. The lead-and-workers team passed it on about half the time and still trailed the S_ref.

This is one model and one padded task, with every arm near the floor. It shows that splitting the context did not rescue the teams here. It does not show that splitting never helps.

## Cost

$8.43 logged in all: pilot $0.43, matching $0.79, main $7.21. OpenRouter credit went from $34.77 to $26.34, which agrees with the logged total.

## Regenerating

```bash
cd experiments/ceilings
.venv/bin/ceilings --root data/design3long check
.venv/bin/ceilings --root data/design3long team-analyze --out results/design3long-2026-11
.venv/bin/python scripts/cost_table.py data/design3long --out results/design3long-2026-11/cost_per_correct.csv
.venv/bin/python scripts/team_extras.py data/design3long --mech results/design3long-2026-11/team_verdicts.json --out results/design3long-2026-11
```
