---
name: server-run
description: 연구실 Server 1(irl-server)에서 breaking-judge 학습·평가를 실행하고 감시하는 규칙. GPU 배정, conda 환경, nohup/tmux 실행, 디스크·스레드 제한, 실행 전 확인이 필요할 때 사용한다. 결과 해석은 experiment-ledger를 쓴다.
---

# Server 1 실행 규칙

공유 서버이고 GPU 2에 하드웨어 오류(Xid 62)가 있다. 규칙을 어기면 다른 사람 작업이나 장비를 망가뜨리므로 예외 없이 따른다.

## 접속과 환경
- 로컬에서 `ssh irl-server`, 작업 폴더 `~/Workspace_Hyundo/breaking-judge`.
- 코드는 로컬 `dev`에서 커밋·push한 뒤 서버에서 `git pull`. 서버에서 직접 고친 코드는 커밋하고 로컬로 가져온다.
- `source scripts/env.sh` 후 `$MLAVL_PY`(= `/home/irl/anaconda3/envs/mlavl/bin/python`)를 쓴다. 비대화형 셸에서 `pip`는 시스템 Python으로 풀리므로 `$MLAVL_PY -m pip`만 쓴다. venv 금지.

## GPU
- 허용: **GPU 0, 1, 3** (2026-11-27 정현도 허락). **GPU 2 절대 금지.**
- 모든 실행에 `CUDA_DEVICE_ORDER=PCI_BUS_ID`와 명시적 `CUDA_VISIBLE_DEVICES`. 스크립트 안에서 `[[ $GPU == 2 ]] && exit 1` 같은 차단을 둔다.
- 실행 전 `nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv`로 남은 메모리를 본다. 실험 하나는 VRAM 1–3GB, 여러 개를 한 GPU에 같이 올려도 된다.
- `OMP_NUM_THREADS=3`, `nice -n 10`으로 CPU를 양보한다.

## 실행 방식
- 설정은 반드시 `scripts/*.sh`에 남긴다. 셸에서 즉석 인자로만 돌리지 않는다.
- 장시간 실행은 `nohup bash scripts/X.sh > logs/<그룹>/X.log 2>&1 &` 또는 tmux. Claude 세션이 끝나도 계속 돌아야 한다.
- 이미 끝난 실행(`summary.json` 존재)은 건너뛰도록 스크립트를 짠다. 중단 후 다시 돌려도 안전해야 한다.

## 실행 전 사람 확인이 필요한 것
- 몇 시간 이상 GPU 점유(Teams › IRL CBNU › Schedule Server Usage 예약은 사람이 한다)
- 수십 GB 이상 다운로드, 데이터 삭제
- 루트 `/`(여유 약 36GB)나 `/data`(여유 약 240GB)를 크게 쓰는 작업. 체크포인트는 `/data/mlavl/ckpt_live`(ckpt 심볼릭 링크).

## 감시
- 진행 확인: 로그 끝줄, `nvidia-smi`, `ps -o pid,etime,cmd -u irl | grep python`.
- 같은 원인으로 두 번 실패하면 멈추고 보고한다. 재시도로 GPU 시간을 쓰지 않는다.
- 다른 사람 자료(`/data/irl`, `/data/docker-data`, ETRI hf_cache)는 건드리지 않는다.
