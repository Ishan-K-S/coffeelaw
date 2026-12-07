# Design 3 extension: GPT-4o-mini (2026-11-28)

This run adds GPT-4o-mini to design 3. It ran after design 3 was frozen on 2026-11-05, so it's an extension and not a pre-registered test. The frozen rules were used as written: the same task family and split, the same arms, the same matching ladder, the same tests, alpha and margin. Nothing was changed after seeing results.

GPT-4o-mini passed the reason gate in design 2. It was left out of design 3 only for cost.

## Setup

- Chain length: d = 6. The pilot tried 12, 9 and 6 with n = 100 each and got solo accuracy 0.27, 0.30 and 0.54. The rule picks the largest d with accuracy between 0.35 and 0.85 (chosen_gpt4omini.txt).
- Budget B = 32,000 tokens. No forced answers during matching, so B stands.
- Matching (openai_openai_gpt-4o-mini.json): L matched max:3, W matched max:5, R matched max:2.2, all within the ±10% band.
- Main run: n = 300 per arm, max_turns 6, 2,100 runs. Every integrity and quality check passed (checks.txt).

## Results (team_tests.csv, team_verdicts.json)

| Team | S_ref | Team acc | S_ref acc | Diff | 95% CI |
|---|---|---|---|---|---|
| L | max:3 | 0.500 | 0.583 | -0.083 | [-0.153, -0.013] |
| W | max:5 | 0.643 | 0.677 | -0.033 | [-0.092, 0.026] |
| R | max:2.2 | 0.517 | 0.583 | -0.067 | [-0.134, 0.001] |

- H5a (no team beats its S_ref) is supported for GPT-4o-mini. The Holm-adjusted p for "not better" is 0.00028 (L), 0.0029 (W) and 0.00069 (R).
- H5b (equivalence within ±0.05) is inconclusive for GPT-4o-mini. No interval sits wholly inside ±0.05, and none sits wholly outside it.
- The tool's overall verdicts read "inconclusive" only because one model can't meet the 2-model rule on its own.

Read together with design 3, two of four models (Mistral and GPT-4o-mini) now support H5a. That count mixes a frozen test with a later one, so it's descriptive, not a pre-registered result.

## Cost

$6.15 for the main run, $7.23 including the pilot and matching (OpenRouter credit used before and after).
