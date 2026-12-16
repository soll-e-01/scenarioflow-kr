# 1차 실험 (미국) 코드

설계와 판정 규칙은 [사전 등록](../../docs/preregistration_us_stage1.md), 원 논문 대비 변경점은 [원본 대비 변경점과 규칙](../../docs/adaptation_rules.md) 참고.

## 구성

```mermaid
flowchart LR
    T["train_parallel.sh<br/>train_seeds.sh<br/>시드별 재학습"] --> G["gpu_queue.sh<br/>generate.py<br/>시나리오 생성 (MPS)"]
    B["run_all.sh CPU 작업<br/>기준 모델 생성 · 재현 점검"] --> E
    G --> E["evaluate.py<br/>채점 · 판정"]
    E --> K["calibrate.py<br/>2단계 단순 보정"]
    E --> F["figures.py · fan_chart.py<br/>결과 문서 그림"]
```

| 파일 | 역할 |
| --- | --- |
| `common.py` | 평가 시점, 포트폴리오 정의와 손익 계산, VaR·ES 추정, 점수(FZ0, Acerbi–Székely, CRPS), 블록 부트스트랩, Newey–West, 판정 규칙 |
| `train_seeds.sh` | 원본 학습 명령으로 시드별 기본 학습 → 롤아웃 미세조정 |
| `train_parallel.sh` | 시드 학습 순차 실행. `MAX_PARALLEL`로 동시 학습 수 지정(16GB 맥은 1) |
| `generate.py` | 모델별 평가 시점마다 30일 시나리오 1,000개 생성, 보유기간 1·5·30일 값만 저장 |
| `gpu_queue.sh` | 학습이 끝난 시드부터 Apple GPU로 생성. 순서: 테스트 구간 → 검증 구간(보정용) → 공개 체크포인트 |
| `run_all.sh` | 학습·생성·기준 모델·재현 점검 일괄 실행 |
| `evaluate.py` | 채점, 시드 평균 vs FHS 비교, 신뢰구간, 판정, 요약 생성 |
| `calibrate.py` | 2단계 단순 보정(고정형·갱신형)을 ScenarioFlow 시드와 FHS에 같은 방식으로 적용 후 재판정 |
| `center_shift.py` | 중심 보정(탐색적, 사전 등록 밖): 시나리오를 과거 치우침만큼 평행 이동한 뒤 재판정 |
| `figures.py` | 결과 문서 그림: VaR 시계열, 하위 구간별 점수 차이 |
| `diagnostics.py` | 사후 진단(사전 등록 밖): 시나리오 분포의 중심·폭, PIT. 판정에 쓰지 않음 |
| `fan_chart.py` | 결과 문서 그림: 평가 시점 두 곳의 30거래일 팬 차트. 매일 경로를 따로 생성(채점과 같은 모델, 난수만 다름) |

## 실행

프로젝트 루트 기준. 원본 환경은 `scripts/setup_upstream.sh`로 설치.

```bash
# 기준 모델(FHS·GARCH)용 arch 패키지
(cd third_party/ScenarioFlow && uv sync --locked --extra baseline-classical --inexact)

# 학습 → 생성 → 재현 점검 (완료 단계는 건너뜀)
nohup bash experiments/us_stage1/run_all.sh > runs/us_stage1/logs/run_all.log 2>&1 &

# 채점·판정
PY=third_party/ScenarioFlow/.venv/bin/python
$PY experiments/us_stage1/evaluate.py --period B10   # 테스트 구간 (주 평가)
$PY experiments/us_stage1/evaluate.py --period A10   # 검증 구간 (평온기 비교)
$PY experiments/us_stage1/calibrate.py               # 2단계 단순 보정 (A10·B10 시나리오 필요)
$PY experiments/us_stage1/center_shift.py            # 중심 보정 (탐색적)
$PY experiments/us_stage1/diagnostics.py --period B10  # 사후 진단: 분포 중심·폭
$PY experiments/us_stage1/figures.py                 # 결과 문서 그림 (evaluate.py 다음)
$PY experiments/us_stage1/fan_chart.py               # 팬 차트 (CPU 수 분)
```

## 평가 구간

| 이름 | 윈도우 시작 인덱스 | 평가 시점 | 예측 대상 기간 | 용도 |
| --- | --- | --- | --- | --- |
| A10 | 4010, 4020, …, 4450 | 45개 | 2016-01-28 ~ 2017-12-06 | 보정 추정, 평온기 비교 |
| B10 | 4481, 4491, …, 5761 | 129개 | 2017-12-08 ~ 2023-02-23 | 주 평가 |

- 기준 모델 시나리오는 5거래일 간격(A5·B5)으로 먼저 만든 뒤 10거래일 간격 시점만 선택(사전 등록 변경 기록)
- 재현 점검은 원본 평가 명령으로 검증 구간 441개 시점 전체를 채점

## 산출물

| 위치 | 내용 | git |
| --- | --- | --- |
| `runs/us_stage1/models/` | 시드별 체크포인트 | 제외 |
| `runs/us_stage1/decks/` | 모델·구간별 시나리오(`.npz`) | 제외 |
| `runs/us_stage1/repro/` | 재현 점검 결과 | 제외 |
| `runs/us_stage1/logs/` | 실행 로그 | 제외 |
| `runs/us_stage1/fan/` | 팬 차트용 매일 경로 | 제외 |
| `results/us_stage1/<구간>/` | `summary.md`, `model_scores.csv`, `comparisons.csv`, `diagnostics.csv` | 포함 |
| `results/us_stage1/calibration/` | 2단계 단순 보정 요약과 표 | 포함 |
| `results/us_stage1/center/` | 중심 보정(탐색적) 요약과 표 | 포함 |
| `docs/figures/` | 결과 문서 그림 | 포함 |

소요 시간은 [원본 대비 변경점과 규칙](../../docs/adaptation_rules.md) 4절 참고.
