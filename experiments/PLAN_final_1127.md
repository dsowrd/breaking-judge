# Final presentation experiments (fixed before the runs, 2026-11-27)

Plan approved by 정현도 2026-11-27. GPUs 0, 1, 3. Each part is committed before it runs; results go to
`experiments/EXPERIMENTS.md` under "Final (M1, M2)". Changes after a result are added as addenda, never edits.

## M2 · Fis-V: MLAVL music and text graph (midterm promise)

Midterm Q&A: "on RG, removing the music input (0.777) or the action-text graph (0.779) left the reproduction (0.775)
unchanged; we will check this on skating as well."

- Runs: `scripts/final_m2_fisv_ablate.sh`. Paper settings (`scripts/run_fisv.sh`), `--ablate no_audio` and
  `--ablate no_text_graph` (same flags as the RG runs), TES and PCS, seeds 0, 1, 2 → 12 runs, 4 per GPU.
- Baseline: the Fis-V reproduction, same seeds (`logs/stdout/fisv_{TES,PCS}_1011_1554.log`, `_s1_1011_1747`,
  `_s2_1011_2110`; avg ρ 0.788). These ran on an older commit; the default path (`--ablate none`) is unchanged since.
- Measure per run: best test ρ and best test MSE over epochs (same protocol as the reproduction).
- Test, per ablation: two-sided paired t-test over the 6 pairs (score × seed), ablation vs reproduction, on ρ.
  Two tests; Bonferroni threshold 0.025 reported beside the uncorrected one.
- Reading fixed now:
  - p ≥ .05: "no measurable effect on Fis-V either", as on RG.
  - ablation lower, p < .05: the component helps on skating (unlike RG); reported as a difference between datasets.
  - ablation higher, p < .05: reported as is.

## M1 · Breaking ablations (added before its runs, see below)

Fixed 2026-11-27, before any M1 run. Code: `ours/train_wdsf_pair.py --feat_ablate {swap,shuffle,upper,lower}` and
`--ablate no_text_graph` (defaults unchanged); evaluation `tools/battle/ablation_eval.py` (written before the runs).

- Base: the confirmed breaking model, `--feat vq2_ft --target Technique`, seeds 0–2 (`logs/wdsf/vq2_ft_Technique_s{0,1,2}`,
  ensemble 0.586, 637 rounds). Same 5 event folds (`ours/wdsf/folds.json`), same inner-validation epoch choice.
- Ablations, 3 seeds each, same settings (as the RG pose-memory ablations):
  - `swap`: each turn gets the codes of a turn from another battle (fixed permutation, rng 0, resampled to its length)
  - `shuffle`: the turn's clips in a fixed random order (codes only; audio keeps its order)
  - `upper` / `lower`: one body half kept, the other set to the mean code (0 after z-scoring)
  - `no_text_graph`: MLAVL text→clip edges removed (same flag as RG)
  - `no_audio`: already run (fifth addendum, `logs/wdsf/na_vq2_ft_Technique_s*`), reported in the same table
- Check, not a test: base seed 0 rerun on the current code (`m1_base_Technique_s0`) should match the stored seed 0.
- Primary test (one): base − swap > 0, paired battle bootstrap of round accuracy on the same rounds, 3-seed
  ensembles, one-sided p < .05. Reading: pass → the breaking gain needs the athlete's own motion, as on RG.
  Fail → we cannot say the model uses the athlete's motion rather than turn-level statistics shared across athletes.
- Secondary (5: shuffle, upper, lower, no_text_graph, no_audio): base − ablation with 95% CI and two-sided p,
  uncorrected and Bonferroni (.01). Readings follow the RG table's questions; a p ≥ .05 is "no measurable effect".
- Secondary scores (Execution) only if time remains, reported as exploratory.
