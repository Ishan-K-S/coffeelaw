# Design 3, long-context follow-up (GPT-4o-mini)

Planned 2026-11-29, after design 3 and its GPT-4o-mini extension had run. It is a follow-up with its
own frozen rules, not part of design 3's pre-registration: it was designed knowing design 3's results.
Every rule below is fixed before any run of this follow-up, the padding pilot included.

## Why

In design 3, every agent held every fact. A team could only lose through how it split and passed on
the work, and it had nothing to gain from splitting the reading. Teams exist mostly for the opposite
case: a large context that one agent must read again every turn, which workers can split so each
reads only its part (the reason coding agents use subagents). In design 3's runs, 83 to 90% of every
arm's spend was input read again. This follow-up makes that reading cost real and lets teams use the
one advantage design 3 removed.

## Task

- The design-3 reason family, sectioned layout, chain length d = 6 (GPT-4o-mini's design-3 value),
  3 parts, 4 options, chance 0.25.
- Each part gets `pad` padding lines mixed in among its chain lines (`reason.generate(..., pad=P)`):
  facts about the same staff and others (lockers, desks, leave, lunch, buses) that never name a shift
  letter or say "works", "shift" or "rota". The chain, the answer and the part boundaries are the
  design-3 instance's, drawn from the same seed; the padding has its own random stream.
- Split `design3long` (seed offset 4,000,000). Main seeds from 0, matching seeds from 10,000,000,
  pilot seeds from 20,000,000.

## Who sees what

- S and S_ref: the whole padded rota, as in design 3.
- Every agent on padded instances (own-view workers, peers and leads, and S and S_ref) is told the
  parts are consecutive pieces of one chain, in order, with the starting fact in part 1.
- L (own view): the lead is shown the question but none of the rota. It must start exactly 3
  workers (design 3: at least 2); the k-th worker it starts is shown part k and nothing else of
  the rota. Until all 3 have
  reported, delegate is the lead's only action. Everything else is design 3's L.
- W (own view): 3 peers (design 3: 4), one per part, each shown only its own part, sharing notes, majority vote.
  Everything else is design 3's W.
- R and W0 are not run: an author and reviewer don't split the reading, and W0 was cut in design 3.

## Settings

- Model: openai/gpt-4o-mini through OpenRouter, provider OpenAI, no fallbacks (configs/openrouter.json),
  temperature 0.7, json_schema replies, as in the design-3 extension.
- Budget B = 64,000 tokens per run (design 3 used 32,000 for GPT-4o-mini; the padded rota makes every
  lone-agent turn longer, and the cap should rarely be what ends a run). max_turns 6 per agent; turn,
  reply and text caps as design 3.
- Padding rule (pilot): run S alone (budget B, max_turns 6) on 50 pilot instances at each of
  P = 20, 40 and 80 lines per part.
  Take the largest P with S's accuracy in 0.35 to 0.85 (design 3's chain-length band). If none is in
  the band, take the largest P with accuracy at least 0.35; if none reaches 0.35, take P = 20. The
  pilot result and the chosen P are written to results/design3long-2026-11/chosen_pad.txt.
- Matching: `ceilings team-match` on 20 instances, for L and W, with design 3's ladder, half and
  tenth rungs and the plus or minus 10% tolerance, plus one rung below S: `low` (no reasoning stage),
  since a team that splits the reading may spend less than one agent at medium depth. A team still
  more than 10% from every rung is reported as unmatched with its gap, compared with the nearest rung
  (labelled), and left out of the verdicts, as in design 3.
- Main: n = 300 paired instances, arms S, L, W and each team's S_ref.

## Tests and labels

- Primary, per team: team minus its S_ref, paired on the 300 main instances (matching instances left
  out). H5a (no team beats its S_ref): exact one-sided McNemar superiority, Holm across the 2 teams;
  supported if every team is shown no more than 0.05 better (one-sided not-better test). H5b
  (within plus or minus 0.05): Newcombe paired TOST. Alpha 0.05, margin 0.05, as design 3.
- With one model, the 2-model rule can't be met, so the result is the model's own verdict
  (`single_model_verdict` in team_verdicts.json), labelled a single-model follow-up.
- Descriptive: each team against the unmatched lone agent S (paired, exact McNemar, Holm across the
  2), tokens, dollars per correct answer, median time per task, and the accepted share of teammates'
  wrong claims (H5c).
- Prediction, written before the runs: with the reading split, each team does better against its
  S_ref than the same team type did on GPT-4o-mini in design 3 (L -0.083, W -0.033). This compares two
  designs that differ in more than the split reading (padding, W's 3 peers instead of 4, L's 3
  workers instead of 2-3, the hint about the parts), so it is descriptive, not a test. There is no
  padded all-view L/W control.

## Integrity

- `ceilings check` must pass, including the new view check: in the own view, each worker or peer's
  first prompt holds every line of its own part and no line of any other part, and the lead's holds
  none; S and S_ref prompts hold every line.
- The pilot runs in its own root, `data/design3long-pilot`, so none of its S runs reach the main
  root's analysis or cost tables. `scripts/choose_pad.py` applies the padding rule and writes
  chosen_pad.txt.
- Order: freeze; pilot (`team-run --arms S --n 50 --seed 20000000` at each pad); matching
  (`team-match --arms L,W --n 20`); main (`team-run --arms S,L,W --n 300 --with-refs`);
  `ceilings check`; `team-analyze --out results/design3long-2026-11`; descriptive numbers with
  `scripts/cost_table.py` and `scripts/team_extras.py` on the main root.
- Runs record this folder's hash (`--prereg-dir prereg/design3long --require-frozen`; padded or
  own-view runs are refused without `--prereg-dir`). Root `data/design3long`. The analysis keeps
  only L and W runs in the own view and S and S_ref runs in the all view.
- Quality: the share of own-view runs where some part was never read (`parts_unread`) is reported,
  with a warning above 10%.
- Spending caps per phase: pilot $3, matching $6, main run $18 (`--max-cost`). A phase that reaches
  its cap stops and is checked before anything else runs.
- Any change after freezing goes in DEVIATIONS.md here, dated, before the run it affects.
