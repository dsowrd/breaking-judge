---
name: final-presentation
description: 심층학습(2026-2) breaking-judge 기말발표 준비 오케스트레이터. 중간발표 약속 대비 완료 실험 현황 정리, 12/1 마감에 맞춘 필수/축소 실험 분류, 실험 실행·감시, 결과표·고찰·덱·대본 작성까지 조율한다. "기말발표 준비", "기말 실험 계획", "결과표 정리", "현황 다시 정리", "덱 업데이트", "이전 결과로 다시", "고찰 보완" 같은 요청에 사용한다. 단순 지표 질문(ρ가 뭐야 등)에는 쓰지 않고 직접 답한다.
---

# 기말발표 오케스트레이터

**실행 모드:** 혼합. 현황·검증은 서브에이전트 위임, 실행은 experiment-runner 위임 후 완료 알림 대기, 계획 판단과 사용자 확인은 메인 세션이 한다. 실험 목록이 작고(10건 미만) 단계마다 사람 확인이 끼므로 Workflow는 쓰지 않는다.

**에이전트:** `results-auditor`(opus, 읽기 전용 검증), `experiment-runner`(sonnet, 실행·기록), `deck-writer`(opus, 결과표·덱).
**스킬:** `experiment-ledger`, `server-run`, `deck-build`.
**현황 페이지:** https://claude.ai/artifact/7wcz191k9T183RZRZzcLVE — 단계가 바뀔 때마다 갱신한다.

## 0단계: 맥락 확인
1. `_workspace/final/`을 확인한다.
   - 없으면 1단계부터.
   - 있고 일부만 고쳐 달라는 요청이면 해당 단계만 다시 한다(예: 결과 하나가 바뀌면 3·4단계만).
   - 새 실험 결과가 들어왔으면 2단계 표의 상태만 갱신하고 3단계로.
2. `git pull`, 서버 `git log -1`로 로컬·서버 코드가 같은지 본다.
3. 오늘 날짜와 마감(12/1 오전)까지 남은 시간을 계산한다.

## 1단계: 중간발표 약속 대비 현황 → `_workspace/final/01_status.md`
- results-auditor에게 맡긴다. 입력: 중간발표 덱(`presentations/2025198001_정현도_중간발표.pptx`), 해설 노트 PDF의 "기말" 언급, `experiments/EXPERIMENTS.md`.
- 출력 표: `중간발표 약속 | 완료 실험 | 핵심 수치 | 출처 | 해석 수준 | 남은 일`.

## 2단계: 필수/축소 실험 분류 → `_workspace/final/02_plan.md`
메인 세션이 판단한다. 기준:
- **필수**: (a) 기말 기본 표(재현값, 우리 개선, ablation)를 채우는 데 빈칸이 되는 것, (b) 중간발표에서 "기말에 하겠다"고 말한 것.
- **축소 가능**: 결론을 바꾸지 않는 반복, 사람 라벨링이 필요한 것, 하루 안에 끝나지 않는 것.
- 각 실험에 예상 GPU 시간(로그의 과거 실행 시간 기준), 필요한 코드 변경, 마감 전 완료 가능 여부를 적는다.
- **사용자 확인을 받은 뒤** 필수 실험의 사전 등록 계획을 `experiments/PLAN_final_<MMDD>.md`로 커밋한다.

## 3단계: 실행 → EXPERIMENTS.md
- 코드 변경(새 ablation 옵션 등)은 메인 세션이 하고 커밋한다. 기본값이 바뀌지 않게 옵션으로만 넣는다.
- experiment-runner에게 스크립트, GPU(0, 1, 3 중), 기대 시간을 넘긴다. 몇 시간 이상이면 실행 전 사용자 확인.
- 끝나면 runner가 기록하고, results-auditor가 사전 등록 기준으로 통과/실패를 판정한다.

## 4단계: 결과표·고찰·덱 → `_workspace/final/04_*`, `05_*`, `presentations/`
- deck-writer가 `deck-build` 스킬 구성으로 결과표와 고찰을 만든다.
- results-auditor가 덱 텍스트의 숫자를 모두 대조한다. 불일치 0건이 될 때까지 deck-writer가 고친다(최대 3회, 이후 사용자에게 보고).
- 렌더링 확인 → Drive 업로드 → 대본 Doc·PDF.

## 데이터 전달
- 단계 산출물: `_workspace/final/{NN}_{agent}_{artifact}.md` (git에 올리지 않음)
- 확정 기록: `experiments/EXPERIMENTS.md`, `experiments/PLAN_final_*.md` (커밋)
- 현황 페이지: ArtifactData로 `tasks`, `runs`, `log` 컬렉션 갱신

## 현황 페이지
- URL: https://claude.ai/artifact/7wcz191k9T183RZRZzcLVE (Data 유형, 저장소 경로 `data/board/{tasks,runs,log}`, Claude가 ArtifactData로 씀)
- `tasks/<id>`: `{title, stage(1-4), status: todo|running|done|blocked|cut, owner, note, updated}`
- `runs/<id>`: `{name, gpu, started, eta, status, result, log}`
- `log/<auto>`: `{at, text}` — 단계 전환, 사용자 결정, 실패를 한 줄씩
- 숫자는 results-auditor 확인 전이면 note에 "(미확인)"을 붙인다.

## 오류 처리
- 에이전트 실패는 한 번 재시도, 또 실패하면 그 결과 없이 진행하고 `02_plan.md`와 현황 페이지에 누락을 적는다.
- 사용량 한도·인증 만료·권한 거부는 재시도하지 않는다. 부분 산출물을 확인하고 사용자에게 알린다.
- 서버 접속 불가: 로컬 기록으로 1·2단계만 하고 실행은 보류.
- 실험이 마감 전 끝나지 않을 것 같으면(남은 시간 < 예상 시간 × 1.5) 축소 목록으로 옮기고 사용자에게 알린다.

## 테스트 시나리오
- 정상: "기말발표 준비 시작" → 01_status, 02_plan 생성 → 사용자 확인 → PLAN 커밋 → 실행 → 결과 기록 → 덱 초안 → 숫자 대조 0건 → 업로드.
- 오류: 서버 GPU 0이 다른 사람 작업으로 꽉 참 → GPU 1/3로 배정, 셋 다 부족하면 실행 보류하고 축소안 제시.
- 부분 재실행: "ablation 표만 다시" → 0단계에서 `_workspace/final/` 확인 → 4단계의 해당 슬라이드만 deck-writer 재호출.
