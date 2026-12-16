# ScenarioFlow-KR

시장 시나리오 생성 모델 [ScenarioFlow](https://github.com/0xC000005/ScenarioFlow)를 연금형 포트폴리오의 꼬리위험(VaR·ES) 기준으로 재검증하고, 한국 시장에 적용하는 프로젝트.

| 구분 | 내용 |
| --- | --- |
| 검증 대상 | ScenarioFlow. OTPP(온타리오 교원연금)·토론토대 연구진, NeurIPS 2026 FMTS 워크숍 |
| 비교 기준 | 필터링 역사적 시뮬레이션(FHS). 상태 매칭 역사적 시뮬레이션(HS), GARCH는 보조 |
| 평가 지표 | 5% VaR·ES 동시 평가 점수 FZ0 (Fissler–Ziegel 계열, Tail-GAN과 같은 계열) |
| 판정 방식 | 사전 등록한 규칙. 겹치는 예측 기간을 반영한 블록 부트스트랩 신뢰구간 |

## 연구 질문

> 지금 시장 상태를 반영하는 생성 모델(ScenarioFlow)이 같은 정보를 쓰는 전통 방법(FHS)보다 연금형 포트폴리오의 30거래일 꼬리위험을 더 잘 잡는지.
>
> 못 잡는다면 단순 보정과 꼬리 학습 중 어느 쪽으로 고쳐지는지.

## ScenarioFlow 개요

- 직전 30거래일의 시장 변수 39개(S&P 500 옵션 내재변동성 25칸, 시장 변수 14개)를 조건으로 다음 30거래일 경로를 생성
- 하루씩 생성: 정규분포 잡음을 조건부 흐름(flow matching)으로 다음 날 변화량으로 바꾸고, 상태를 갱신한 뒤 다음 날로 넘어감
- 원 논문 평가: 변수별 분포 정확도(CRPS), 90% 구간 포함률

![ScenarioFlow 생성 과정](docs/figures/upstream/flow-transport.png)

*생성 과정. 잡음 → 조건부 흐름 변환 → 다음 날 변화량 → 상태 갱신 → 시장 변수 출력을 30거래일 반복 (원 저장소 그림)*

![SPX·VIX·미국 10년물 생성 예시](docs/figures/upstream/joint-factor-fans.png)

*생성 예시. 위는 평온기(2017-05-12까지), 아래는 변동기(2016-12-16까지)를 조건으로 생성. 띠는 생성 분포, 점선은 실제 경로 (원 저장소 그림)*

<details>
<summary>모델 구조 (원 저장소 그림)</summary>

![ScenarioFlow 모델 구조](docs/figures/upstream/scenarioflow-architecture.png)

</details>

원 저장소 그림 출처: [ScenarioFlow](https://github.com/0xC000005/ScenarioFlow) 커밋 83e7c3d, MIT License(© 2026 ScenarioFlow contributors). 라이선스 사본은 `docs/figures/upstream/LICENSE`.

## 배경

원 논문 벤치마크는 2016~2017년 검증 구간만 채점함. 위기 구간이 모두 빠져 있음.

```mermaid
gantt
    title 데이터 구간과 채점 범위 (예측 대상 기간 기준)
    dateFormat YYYY-MM-DD
    axisFormat %Y
    section 학습
    학습 구간                 :done, 2000-01-03, 2016-01-27
    section 원 논문 채점
    검증 구간 · 평온기         :active, 2016-01-28, 2017-12-06
    section 이 프로젝트 채점
    테스트 구간 · 위기 포함     :crit, 2017-12-08, 2023-02-23
    section 주요 사건
    VIX 급등                  :milestone, 2018-02-05, 0d
    코로나 급락                :milestone, 2020-03-16, 0d
    금리 급등                  :milestone, 2022-06-13, 0d
```

- 채점 대상도 변수별 분포 정확도(CRPS)뿐. 연금이 관리하는 포트폴리오 손실 꼬리는 평가 밖
- 이 프로젝트는 2017-12 ~ 2023-02 테스트 구간에서 포트폴리오 VaR·ES를 채점

## 평가 흐름

```mermaid
flowchart LR
    S["시장 상태<br/>39개 변수"] --> SF["ScenarioFlow<br/>재학습 시드 3개"]
    S --> FHS["FHS · HS · GARCH"]
    SF --> P["30일 시나리오<br/>시점당 1,000개"]
    FHS --> P
    P --> L["연금형 포트폴리오<br/>손익 분포"]
    L --> R["5% VaR · ES"]
    R --> Z["FZ0 점수<br/>실현 손익과 비교"]
    Z --> D["블록 부트스트랩 신뢰구간<br/>사전 등록 규칙으로 판정"]
```

## 진행 현황

| 단계 | 내용 | 상태 |
| --- | --- | --- |
| 원본 재현 | 공개 체크포인트·기준 모델의 원 논문 수치 재현 | 완료 |
| 1차 실험(미국) 1단계 | ScenarioFlow 시드 3개 vs FHS, 테스트 구간 129개 시점 | 완료: 구분 불가 ([결과](docs/results_us_stage1.md)) |
| 1차 실험(미국) 2단계 | 단순 보정(고정형·갱신형), 중심 보정(탐색적), 꼬리 학습 | 단순 보정·중심 보정 완료: 둘 다 고쳐지지 않음. 꼬리 학습 검토 |
| 2차 실험(한국) | 데이터 수집·교차 점검 | 완료 |
| 2차 실험(한국) | 패널 구축, 같은 비교 | 예정 |

## 문서

| 문서 | 내용 |
| --- | --- |
| [원본 대비 변경점과 규칙](docs/adaptation_rules.md) | 평가 설계 변경, 판정 규칙, 데이터 수집 규칙, 실행 환경, 사전 등록 원칙 |
| [데이터 명세](docs/data.md) | 미국·한국 데이터 출처와 기간, 교차 점검 결과, 한국판 변수 초안 |
| [사전 등록](docs/preregistration_us_stage1.md) | 1차 실험 설계 고정본과 변경 기록 |
| [1차 실험 결과](docs/results_us_stage1.md) | 소재 · 퀀트 · 통계 3쪽 요약 |
| [실험 코드](experiments/us_stage1/README.md) | 1차 실험 스크립트 구성과 실행 순서 |

## 디렉터리 구조

```
├── docs/                          문서
│   └── figures/                   결과 그림, 원 저장소 그림(upstream/)
├── experiments/us_stage1/         1차 실험 코드 (생성 · 채점 · 판정 · 보정)
├── results/us_stage1/             1차 실험 결과 요약
├── scripts/
│   ├── setup_upstream.sh          원본 설치, 가중치 다운로드, 추론 확인
│   ├── fetch_public_data.py       ECOS · FRED 수집
│   ├── check_kr_data.py           한국 원자료 교차 점검
│   └── make_bloomberg_template.py 블룸버그 엑셀 템플릿 생성
├── templates/bloomberg_template.xlsx
├── third_party/ScenarioFlow/      원본 코드 (서브모듈, 커밋 83e7c3d 고정)
├── data/                          원자료 (git 제외)
└── runs/                          체크포인트 · 시나리오 · 로그 (git 제외)
```

## 실행 환경

```bash
git clone --recurse-submodules https://github.com/soll-e-01/scenarioflow-kr.git
brew install uv
./scripts/setup_upstream.sh
```

- 원본 README는 Linux 기준. macOS용 조정(Python 3.13 고정, 다운로드 타임아웃)은 설치 스크립트에 반영
- 1차 실험 실행 순서는 [실험 코드](experiments/us_stage1/README.md) 참고

## 데이터와 라이선스

| 대상 | 조건 |
| --- | --- |
| 원본 코드 | MIT. 원본에 포함된 Moirai 체크포인트는 비상업용 |
| 원본 데이터 | 연구 재현용. OptionMetrics/WRDS, Yahoo Finance, FRED 약관 적용 |
| 한국 데이터 | KRX, 한국은행 ECOS, FRED, MSCI 약관 적용. 원자료는 저장소에 올리지 않음 |
| 원본 그림 | `docs/figures/upstream/`. MIT, 출처와 라이선스 사본 포함 |

원 논문 인용은 원본 저장소의 `CITATION.cff` 기준.
