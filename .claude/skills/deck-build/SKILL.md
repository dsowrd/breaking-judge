---
name: deck-build
description: 심층학습 기말발표 덱과 대본을 만드는 규칙. 결과표·고찰을 슬라이드 구성에 맞게 정리하거나, python-pptx로 덱을 빌드·렌더링·업로드할 때 사용한다. 중간발표 덱 수정에도 쓴다. 결과 숫자 확인은 experiment-ledger를 쓴다.
---

# 발표 자료 규칙

## 과목 조건
- 기말발표: 중간발표에서 제시한 개선 방향의 실험을 끝내고 결과와 고찰을 발표한다.
- 제출: **12/1(화) 오전 e-campus**(사람이 제출). 발표 12/1 또는 12/8 13:00.
- 청중 절반이 외국인 → 슬라이드는 영어, 발표 말과 대본은 한국어.

## 형식
- 1차 발표 덱 양식(중간발표 `slides/midterm/build2.py`의 레이아웃·색·각주 방식)을 이어 쓴다. 새 빌드는 `slides/final/build.py`.
- 표지 날짜 = 제출 마감일. 첫 장에 "Builds on MLAVL (Xu et al., CVPR 2025) + Bailando (Siyao et al., CVPR 2022)"를 밝힌다.
- 7쪽 내외, 한 쪽 한 메시지, 제목 문장이 결론을 말한다. 슬라이드만 읽어도 이해되게 쓴다.
- 의미 없는 지표를 넣지 않는다. 표에는 비교 기준(재현값, 규칙)을 같은 표에 둔다.
- 영상은 자동 재생·반복. 출처를 각주에.
- 대본은 슬라이드 노트가 아니라 별도 Claude Doc(해설 + 대본 + 예상 질문), PDF로도 내보낸다.

## 구성 기본안 (결과에 따라 조정)
1. Title — MLAVL 기반 재현 + 개선임을 밝힘
2. Recap — 중간발표까지: 재현값, RG 포즈 코드 개선, 기말 계획
3. Task on breaking — WDSF 5개 심사 항목, 라운드 비교, 기준선(규칙·댄서 실력·심판 일치)
4. Method — MLAVL(원 논문 부분 회색) + 우리 추가(포즈 코드, 비교형 학습)를 색으로 구분
5. Main results — 재현값 / 우리 개선 / 기준선을 한 표에
6. Ablation — 중간발표 RG ablation과 같은 질문 순서로 브레이킹 결과를 나란히
7. Discussion & limits — 무엇이 되고 무엇이 안 되는가, 벤치마크로서의 의미(교수님 피드백), 향후

## 원 논문 기여와 우리 기여 구분
- 표 행 이름에 출처를 쓴다: `MLAVL (paper)`, `MLAVL (our reproduction)`, `+ pose codes (ours)`.
- 그림에서 원 논문 모듈은 회색, 우리 모듈은 강조색.
- 원 논문 그림·수식을 쓰면 각주에 출처.

## 빌드와 확인
- 스크래치 venv: `~/anaconda3/bin/python -m venv <scratchpad>/pv && <scratchpad>/pv/bin/pip install python-pptx`
- 렌더링: 서버에 scp → `soffice --headless --convert-to pdf` → `pdftoppm -r 80 -png`로 쪽마다 눈으로 확인(넘침, 겹침, 빈 칸).
- 빌드 후 텍스트를 추출해 results-auditor에게 숫자 대조를 맡긴다.

## 업로드
Drive 폴더 `1ldzwePCgc0fvhxp4RdszsZXgXWmKY_4O`에 같은 이름으로 덮어쓴다:
`rclone copyto "presentations/<f>" "etri_gdrive:<f>" --drive-root-folder-id 1ldzwePCgc0fvhxp4RdszsZXgXWmKY_4O` 후 `rclone cat ... | cmp -`로 확인.
