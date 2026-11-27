---
name: experiment-ledger
description: breaking-judge의 실험 결과를 찾고, 지표를 계산·해석하고, experiments/EXPERIMENTS.md에 기록하는 방법. 결과 숫자의 출처 확인, 재현값·개선·ablation 비교, p값·신뢰구간 해석, 실험 기록 추가가 필요할 때 사용한다. 실험 실행 절차는 server-run, 슬라이드 작성은 deck-build를 쓴다.
---

# 실험 기록과 지표 해석

이 프로젝트는 "논문 수치와 다르면 숨기지 않는다", "사전 등록한 검정만 확인된 결과로 부른다"는 규칙을 따른다. 발표에서 숫자 하나가 틀리면 전체 신뢰가 무너지므로, 모든 숫자는 출처와 함께 다룬다.

## 출처 우선순위
1. 서버 원본: `~/Workspace_Hyundo/breaking-judge/logs/stdout/*.log`(RG·Fis-V), `logs/wdsf/<name>/summary.json`(브레이킹), `logs/aqa_pose/*.log`(코드북)
2. 저장소 기록: `experiments/EXPERIMENTS.md`, `experiments/PLAN_*.md`(사전 등록), `experiments/benchmark_wdsf.csv`
3. 발표 자료: `slides/midterm/ablation.json`, 덱, 해설 노트 PDF

아래쪽 출처의 숫자는 위쪽과 맞는지 확인한 뒤에만 쓴다.

## 집계 도구
- RG·Fis-V 로그 요약: `$MLAVL_PY scripts/summarize_runs.py --seeds <logs...>` (서버). 출력의 best ρ, best MSE를 쓴다.
- 브레이킹 엄격 평가: `ours/eval_pair.py`(배틀 단위 부트스트랩 95% CI, 규칙 대비 p), 벤치마크 표 `tools/battle/benchmark_table.py`.
- 짝지은 t-검정 재계산: `scipy.stats.ttest_rel(a, b)` — 종목×seed가 같은 실행끼리 짝을 맞춘다(RG 12쌍, Fis-V 6쌍).

## 지표 정의 (발표에서 질문받는 부분)
- **ρ**: 테스트 영상(RG 기구당 50, Fis-V 100)의 Spearman 순위 상관. 학습 중 가장 높은 test ρ(원 코드 방식). 평균은 산술 평균, 논문 비교용으로 Fisher z 평균을 함께 적는다.
- **MSE**: 원래 점수 단위. 학습 중 가장 낮은 test MSE.
- **브레이킹 round accuracy**: 라운드마다 두 댄서 중 심판 평균이 높은 쪽을 맞힌 비율. 기준선은 규칙("두 번째(blue) 댄서 승"), 참고 상한은 댄서 실력(다른 대회 성적)과 심판 반반 일치.
- **within-battle**: 한 배틀 안 두 라운드의 순서를 맞힌 비율(신원 정보 무관, 우연 0.5).

## 해석 규칙
- 차이가 seed 표준편차(RG 종목별 ±0.01–0.04) 안이고 p > 0.05이면 "차이 없음"으로 쓴다. 숫자가 높아도 "개선"이라고 쓰지 않는다.
- 검정을 여러 개 했으면 보정 전후를 함께 적는다(Bonferroni 0.05/검정 수).
- 사전 등록 없이 결과를 보고 고른 분석은 `탐색적`으로 표시한다.
- 원인 설명은 실험으로 확인하지 않았으면 `추정`으로 쓴다.

## EXPERIMENTS.md 기록 형식
해당 Phase 절에 한 줄씩 추가한다:
`| 날짜 | git commit | 데이터/점수 | 주요 인자(스크립트) | GPU | 시간 | 최대 VRAM | best ρ (ep) | best MSE (ep) | 비고 |`
브레이킹은 `| 설정 | target | seeds | round acc [CI] | 규칙 대비 p | within | 비고 |`를 쓴다. 표 아래에 한 단락으로 "읽는 법"을 적고, 사전 등록 계획의 통과/실패를 먼저 밝힌다.

## 사전 등록
새 비교 실험은 실행 전에 `experiments/PLAN_<주제>_<MMDD>.md`에 가설, 주 검정(하나), 통과 기준, 부 검정을 적고 커밋한다. 결과를 본 뒤 기준을 바꾸지 않는다. 바꿔야 하면 "부록(addendum)"으로 새로 등록한다.
