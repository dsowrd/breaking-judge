# Extension after the course (pre-registration, 2026-12-08)

Fixed 2026-12-08, before any scored run below. The course talk is over; this starts the benchmark direction
(a breaking-judging benchmark built on the WDSF judge scores). Two parts, chosen by 정현도: a zero-shot
video-language-model (VLM) baseline, and more matched data. Results are reported whatever they show, next to the
earlier ones, never in their place. Server 1, GPUs 0/1/3 only. Videos stay on the server; no video, frame or name is
sent to an outside service (this is why only open models run locally and no API model is used).

What was looked at before fixing this plan: video titles, athlete names, battle/round counts and durations of the new
events (needed for matching). No score of H3 was read, no VLM answer was scored.

## D · Data: what more can be matched

Channel list refreshed 2026-12-08 (`/data/mlavl/datasets/wdsf/yt_1208/`, 1,783 videos, 15 livestreams); WDSF pages
scraped for 2026-10 … 2026-12 (`/data/mlavl/datasets/wdsf_1208`, 8 competitions, 147 battles, 342 rounds).

- Single-battle videos are nearly exhausted: of 101 unused 1 vs 1 videos from 2022 on, 36 belong to two new events
  (below), 4 to Porto International Series Youth 2026, and the rest to events without WDSF slider pages (World Games
  2022, Montreal Challenge) or to early rounds that have no page (Top 32/64).
- **H3 (new holdout)**: Asian Championship Hong Kong 2026 (21–22 Nov) and World Championships Paris 2026 (4–6 Dec),
  Adult, Top 8 to Final: **32 battles, 83 rounds, 32 videos** (`tools/battle/wdsf_h3_prep.py` →
  `/data/mlavl/datasets/wdsf_h3`). Both events happened after every model, feature, codebook, turn detector and test in
  this repository was fixed (last training 2026-12-01), so H3 is a test set nothing here could have been tuned on.
  H3 is not used for training anything until H1 and the VLM numbers on it are reported.
- Not started (needs a separate go: tens of GB): mining the 15 livestreams (Top 16/32 of Shanghai 2025 Youth, Porto
  2025 Youth, Wuxi 2024 Youth, Paris 2026, Hong Kong 2026 …) by cutting them into battles.

## V · Zero-shot VLM judge

- Model: `Qwen/Qwen3-VL-8B-Instruct` (open weights, bf16, one GPU), no fine-tuning, no examples.
- Input per round: the red turn and the blue turn (`wdsf_turns.csv`, same segmentation as every model here), each
  without its first and last 2 s, 32 frames at 448×256, no audio, no names. Script `tools/battle/vlm_judge.py`
  (prompt, criterion definitions and decoding are in the file and are part of this plan).
- Answer: logit("A") − logit("B") at the first answer token. Each question is asked in both letter assignments and
  the two blue-minus-red differences are averaged, so letter and presentation-order preference cancel.
- The prompt is written once and not tuned. Mechanics pilot only (does it run, tokens, speed): 4 rounds of the 2022
  events (`--set wdsf22 --limit 4`), accuracy not computed. If the pilot forces a change of prompt or frame count for
  technical reasons (memory, API), the change is written here before the scored run.
- Pilot done 2026-12-08 (4 rounds, `total` only, raw logits looked at, accuracy not computed, outputs deleted).
  Technical changes it forced, none to the prompt, frames or sets: (1) the clips are decoded with PyAV and passed as a
  frame list (the helper library's video reader fails with the installed torchvision); (2) the last projection for
  the two letters is redone in float32 because bf16 logits come in steps of 0.25 and would tie (checked equal within
  0.5 on every query); (3) environment: `/data/mlavl/envs/vlm`, torch 2.15.0+cu132, transformers 5.27.0,
  `USE_HUB_KERNELS=0`. About 4,000 input tokens and 1.5 s per query; the main set is about 7,700 queries.
  The four pilot rounds showed a strong preference for the letter A, which is what the two-order average removes.
- Questions: Technique, Execution, Vocabulary, Originality, Musicality, Overall (`total`).
- Sets: main (5-slider events, the 640-round set), 2022 events (`total` only), Chengdu 2026 youth holdout, H3.

Tests

- **V1 (primary, one test)**: Technique on the 637 rounds of the pose models (rounds of
  `logs/wdsf/vq2_ft_Technique_s0/predictions.csv`), round accuracy > blue rule on the same rounds (0.523), one-sided
  battle bootstrap (5000, seed 0) p < .05 (`tools/battle/vlm_eval.py`, same `show` as the holdout evaluations).
  Pass → a general VLM, without any breaking label, reads Technique better than the order rule. Fail → it does not,
  and the benchmark is not solved by an off-the-shelf VLM.
- V2 (descriptive, no verdict): VLM − MLAVL (`vq2_ft`, 10-seed ensemble, seeds 0–9) on the shared rounds, paired
  battle bootstrap, two-sided p and 95% CI.
- Descriptive: the other five questions against their own blue rule and 50%; the three holdouts; hand-labelled vs
  automatic turns; how often the two letter assignments disagree (a measure of how much of the raw answer is
  position preference).
- Optional, descriptive only, after the 8B runs: `Qwen/Qwen3-VL-32B-Instruct` on two GPUs, same script.

Known limits, stated in advance: no audio (Musicality is judged from movement alone); the broadcast may show a name
banner inside a turn (trimmed ends reduce it, not removed); the model may have seen these public videos in
pre-training, but not paired with judge sliders, and H3 is newer than any plausible training cut-off.

## H · Existing model on the new holdout

- Runs: `ours/wdsf_holdout.py --holdout h3 --feat vq2_ft --target {Technique, Execution} --seed {0,1,2}` (trained on
  the whole main set, the Chengdu-holdout protocol unchanged), pipeline `scripts/ext_1208_h3.sh` (features, saved
  turn detector, fine-tuned YOLO pose, saved codebooks).
- **H1 (primary, one test)**: Technique, 3-seed ensemble, round accuracy on H3 > blue rule on the same rounds,
  one-sided battle bootstrap p < .05. This is a fresh, never-seen confirmation of the result that F1 could not
  replicate on new seeds (p .103).
  Pass → the Technique model beats the rule on events it could not have been tuned on. Fail → no support from H3;
  with 83 rounds / 32 battles the test can only detect a large margin (about +0.13), so a fail is weak evidence
  against, and is reported with the confidence interval.
- Descriptive: Execution; rounds whose two athletes are both outside the training set; the VLM on the same rounds.

V1 and H1 are separate claims, each at .05, reported separately.
