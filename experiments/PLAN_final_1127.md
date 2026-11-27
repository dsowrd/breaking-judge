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
