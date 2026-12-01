# Follow-up experiments after the final deck (pre-registration, 2026-12-01)

Fixed 2026-12-01, before any run below. The final talk moved to the following week; the deck stays as submitted
(`presentations/2025198001_정현도_기말발표.pptx`). These results are added as explanation (script, notes, Q&A), not as
deck edits, and are reported whatever they show. The tests on pp. 5–6 of the deck keep their original verdicts.

Common setting: breaking, `ours/train_wdsf_pair.py --target Technique`, defaults unchanged (inner-validation epoch
choice, 5 event folds `ours/wdsf/folds.json`), round accuracy on the rounds shared by the compared runs, ensembles =
mean of seed predictions, battle bootstrap 5000 (seed 0). Server 1, GPUs 0/1/3 only. Scripts:
`scripts/followup_1201.sh` (runs + evaluation). Seeds 0–2 of `vq2_ft_Technique` and `m1_swap_Technique` already exist.
Training is not bitwise reproducible on shared GPUs (M1 rerun check), so each seed is one draw.

## F1 · Confirmation on unseen seeds (addresses "test fixed after seeing seed 0")

- Runs: `vq2_ft_Technique_s{3..9}` (7 new seeds, `--feat vq2_ft`).
- Test (one): 7-seed ensemble of seeds 3–9 only, round accuracy > blue rule on the same rounds, one-sided battle
  bootstrap p < .05 (`ours/eval_pair.py`, the evaluation of the original primary test).
- Pass → the Technique result holds on seeds never seen when the test was fixed. Fail → it does not replicate at
  this level; the deck's 0.586 then rests on seeds 0–2 only and is reported with this caveat.

## F2 · Swap test with 10 seeds (powered follow-up of the failed M1 primary)

- Runs: `vq2_ft_Technique_s{3..9}` (shared with F1) and `m1_swap_Technique_s{3..9}` (`--feat_ablate swap`, same fixed
  permutation as M1).
- Test (one): 10-seed ensembles (seeds 0–9), base − swap > 0, paired battle bootstrap, one-sided p < .05
  (`tools/battle/ablation_eval.py --seeds 0 … 9`).
- This is a new follow-up test. The M1 primary test stays **failed** (p .168) and is reported as such; F2 is
  reported next to it, never in its place.
- Pass → with seed noise reduced, the breaking model uses the athlete's own motion (as on RG). Fail → still cannot say so.

## F3 · Codebook needed? on breaking (fills the "not run" cell of p. 6)

- Feature: `pc2_ft` = continuous pose statistics of the same fine-tuned pose (`tools/battle/choreo_memory.py cont`,
  `WDSF_POSE_TAG=2_ft`): per clip mean / std / mean |change| of the 36 body-part channels fed to the VQ-VAEs,
  108-d, same clips (has_pose copied from `vq2_ft`). Design as the RG `posecont` ablation.
- Runs: `pc2_ft_Technique_s{0..9}`.
- Test (secondary, two-sided as on RG): 10-seed ensembles, base (`vq2_ft`, seeds 0–9) − `pc2_ft`, paired battle
  bootstrap, 95% CI and two-sided p. p ≥ .05 → "no measurable difference: the codebook is not needed" (as on RG,
  0.801 vs 0.798). Base better (p < .05) → the codebook helps on breaking. Continuous better → it hurts.
- Also reported (no test): `pc2_ft` 10-seed ensemble vs the rule (`ours/eval_pair.py`).

## Not done

Execution swap, opponent-aware model (new design, not verifiable in a week).

## Correction policy

Wrong runs (crash, wrong flag) are rerun with the same name after deleting their folder, and the reason is logged
in `experiments/EXPERIMENTS.md`. No other run is repeated or dropped.
