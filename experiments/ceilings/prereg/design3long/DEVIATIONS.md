# Deviations: design 3 long-context follow-up

## 2026-11-30, after every run: one script renamed in PLAN.md

- **What changed:** the descriptive-numbers script named in the "Order" step got a new name, `scripts/team_extras.py`. PLAN.md now uses that name. It is the same script, and nothing else in the plan changed.
- **What did not change:** every rule, test, threshold, seed, budget and run, and every result, is exactly as frozen.
- **The hash:** the frozen config, `config_frozen.json` (hash `6ddec9f1…`), is unchanged. Its `plan_sha256` still records the plan as frozen: `4686929d…`. PLAN.md now hashes to `5e0455a6…`. The only difference between the two is that one file name.
