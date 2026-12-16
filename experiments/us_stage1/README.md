# 1차 실험 (미국): 실행 코드

- 설계와 판정 규칙: [사전 등록](../../docs/preregistration_us_stage1.md)
- 원 논문과 달라진 점: [원본 대비 바뀐 점과 새 규칙](../../docs/adaptation_rules.md)

## 파일

| 파일 | 하는 일 |
| --- | --- |
| `common.py` | 기간과 창 번호, 포트폴리오 정의와 손익 계산, VaR·ES 추정, 점수(FZ0, Acerbi–Székely, CRPS), 블록 부트스트랩, Newey–West, 판정 규칙 |
| `train_seeds.sh` | 원본 학습 명령으로 시드별 기본 학습과 경로 미세조정 |
| `train_parallel.sh` | 시드 학습을 차례로 돌림. `MAX_PARALLEL`로 동시 학습 수를 정함(16GB 맥은 1) |
| `generate.py` | 모델별로 창마다 30일 경로 1,000개를 만들고, 1·5·30일 시점 값만 저장 |
| `gpu_queue.sh` | 학습이 끝난 시드부터 Apple GPU로 생성. 순서는 테스트 구간 → 보정용 검증 구간 → 공개 체크포인트 |
| `run_all.sh` | 위 과정과 기준 모델 생성, 재현 점검을 한 번에 실행 |
| `evaluate.py` | 채점, 시드 평균과 FHS 비교, 신뢰구간, 판정, 요약 문서 작성 |

## 실행

프로젝트 루트에서 실행한다. 원본 환경은 `scripts/setup_upstream.sh`로 설치한다.

```bash
# 기준 모델(FHS·GARCH)에 필요한 arch 패키지
(cd third_party/ScenarioFlow && uv sync --locked --extra baseline-classical --inexact)

# 학습 → 생성 → 재현 점검. 끝난 단계는 건너뛰므로 다시 실행해도 된다
nohup bash experiments/us_stage1/run_all.sh > runs/us_stage1/logs/run_all.log 2>&1 &

# 채점과 판정
PY=third_party/ScenarioFlow/.venv/bin/python
$PY experiments/us_stage1/evaluate.py --period B10   # 테스트 구간 (주 평가)
$PY experiments/us_stage1/evaluate.py --period A10   # 검증 구간 (보정·평온기 비교)
```

## 구간과 창

| 이름 | 창 번호 | 창 수 | 미래 구간 | 쓰임 |
| --- | --- | --- | --- | --- |
| A10 | 4010, 4020, …, 4450 | 45 | 2016-01-28 ~ 2017-12-06 | 보정 추정, 평온기 비교 |
| B10 | 4481, 4491, …, 5761 | 129 | 2017-12-08 ~ 2023-02-23 | 주 평가 |

- **기준 모델 경로:** 5거래일 간격으로 먼저 만든 경로(A5·B5)에서 10거래일 창만 골라 쓴다. 이유는 사전 등록 변경 기록에 있다.
- **재현 점검:** 원본 평가 명령으로 검증 구간 441창 전체를 채점한다.

## 산출물

| 위치 | 내용 | git |
| --- | --- | --- |
| `runs/us_stage1/models/` | 시드별 체크포인트 | 제외 |
| `runs/us_stage1/decks/` | 모델·구간별 경로 (`.npz`) | 제외 |
| `runs/us_stage1/repro/` | 재현 점검 결과 | 제외 |
| `runs/us_stage1/logs/` | 실행 기록 | 제외 |
| `results/us_stage1/<구간>/` | `summary.md`(요약), `model_scores.csv`, `comparisons.csv` | 포함 |

소요 시간은 [원본 대비 바뀐 점과 새 규칙](../../docs/adaptation_rules.md) 4절에 있다.
