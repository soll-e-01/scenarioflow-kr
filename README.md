# ScenarioFlow-KR: 시장 시나리오 생성기를 연금 포트폴리오 꼬리 위험으로 검증

[ScenarioFlow](https://github.com/0xC000005/ScenarioFlow)를 연금형 포트폴리오의 꼬리 위험 관점에서 다시 검증하고, 한국 시장에 적용하는 프로젝트.
ScenarioFlow는 OTPP(온타리오 교원연금) 소속 연구진이 낸 시장 시나리오 생성 모델이다(NeurIPS 2026 FMTS 워크숍). 1저자는 토론토대에도 소속돼 있다.

## 연구 질문

> 지금 시장 상태를 반영하는 생성 모델이, 같은 정보를 쓰는 전통 방법(FHS)보다 연금형 포트폴리오의 30일 꼬리 위험을 더 잘 잡는가?
> 못 잡는다면 단순 보정과 꼬리 학습 중 어느 쪽으로 고쳐지는가?

- **검증 대상:** ScenarioFlow. 내재변동성 표면을 포함한 시장 상태 39개 변수를 조건으로, 앞으로 30일의 시장 경로를 생성한다.
- **비교 대상:** 필터드 히스토리컬 시뮬레이션(FHS). 실무에서 쓰는 전통 방법이다. 히스토리컬 시뮬레이션(HS)과 GARCH도 같이 본다.
- **채점 기준:** VaR와 ES를 함께 채점하는 FZ0 점수(Fissler–Ziegel 계열). Tail-GAN(Cont et al.)이 꼬리 위험 학습에 쓴 점수와 같은 계열이다.

## 왜 다시 검증하나

- **채점 구간:** 원 논문은 검증 구간(2016~2017년 평온기)만 채점했다. 2018년 변동성 급등, 2020년 코로나, 2022년 금리 충격이 채점에서 빠져 있다.
- **채점 대상:** 원 논문은 변수 하나하나의 분포를 채점했다. 연금이 관리하는 것은 포트폴리오 전체 손실의 꼬리다.

```mermaid
flowchart LR
    S["시장 상태<br/>(39개 변수)"] --> SF["ScenarioFlow<br/>시드 3개"]
    S --> FHS["FHS · HS · GARCH"]
    SF --> P["30일 경로<br/>창마다 1,000개"]
    FHS --> P
    P --> L["연금형 포트폴리오<br/>손익 분포"]
    L --> R["5% VaR · ES"]
    R --> Z["FZ0 점수<br/>(실현 손익과 비교)"]
    Z --> D["블록 부트스트랩 신뢰구간<br/>→ 사전 등록한 판정"]
```

원 논문과 달라진 점은 [docs/adaptation_rules.md](docs/adaptation_rules.md)에 정리했다.

## 진행 상황

| 실험 | 내용 | 상태 |
| --- | --- | --- |
| 원본 재현 | 공개 체크포인트와 기준 모델이 원 논문 수치를 내는지 확인 | 완료 |
| 1차 (미국) 1단계 | ScenarioFlow 시드 3개 vs FHS. 테스트 구간 2017-12 ~ 2023-02, 129창 | 진행 중 |
| 1차 (미국) 2단계 | 단순 보정, 꼬리 학습 | 1단계 판정 뒤 |
| 2차 (한국) | 데이터 수집과 점검 | 완료 |
| 2차 (한국) | 패널 구축, 같은 비교 | 예정 |

## 문서

| 문서 | 내용 |
| --- | --- |
| [docs/adaptation_rules.md](docs/adaptation_rules.md) | 원본 대비 바뀐 점과 새 규칙 (평가 설계, 판정, 데이터 수집, 실행 환경, 사전 등록) |
| [docs/data.md](docs/data.md) | 데이터 명세. 미국·한국 데이터의 출처, 기간, 점검 결과, 한국판 변수 초안 |
| [docs/preregistration_us_stage1.md](docs/preregistration_us_stage1.md) | 1차 실험 사전 등록과 변경 기록 |
| [experiments/us_stage1/README.md](experiments/us_stage1/README.md) | 1차 실험 코드와 실행 방법 |

## 저장소 구조

```
├── docs/                          문서
├── experiments/us_stage1/         1차 실험 코드: 생성, 채점, 판정
├── results/us_stage1/             1차 실험 결과 요약
├── scripts/
│   ├── setup_upstream.sh          원본 설치, 가중치 받기, 작은 추론으로 확인
│   ├── fetch_public_data.py       ECOS·FRED 데이터 받기
│   ├── check_kr_data.py           한국 원자료 교차 점검
│   └── make_bloomberg_template.py 블룸버그 엑셀 템플릿 만들기
├── templates/bloomberg_template.xlsx
├── third_party/ScenarioFlow/      원본 코드 (git 서브모듈, 커밋 83e7c3d 고정)
├── data/                          원자료 (git 제외)
└── runs/                          모델, 경로, 로그 (git 제외)
```

## 시작하기

```bash
git clone --recurse-submodules <이 저장소 주소>
brew install uv
./scripts/setup_upstream.sh   # 원본 설치, 가중치(약 11MB) 받기, 작은 추론으로 확인
```

원본 README는 Linux 기준이다. macOS에서는 아래 두 가지를 맞춘다. 스크립트에 이미 반영했다.

- **Python 버전:** 3.13으로 고정한다. torch 2.13 휠이 3.14까지만 있다.
- **다운로드:** 타임아웃을 늘린다.

1차 실험 실행 방법은 [experiments/us_stage1/README.md](experiments/us_stage1/README.md)에 있다.

## 데이터와 라이선스

- **원본 코드:** MIT 라이선스. 원본의 Moirai 체크포인트는 비상업용이다.
- **원본 데이터:** 연구 재현용이다. OptionMetrics/WRDS, Yahoo Finance, FRED 약관을 따른다.
- **한국 데이터:** KRX, 한국은행 ECOS, FRED, MSCI 각 제공처 약관을 따른다. 그래서 `data/`는 git에 올리지 않는다. 받는 방법과 점검 결과는 [docs/data.md](docs/data.md)에 있다.
- **인용:** 원 논문을 인용할 때는 원본 저장소의 `CITATION.cff`를 따른다.
