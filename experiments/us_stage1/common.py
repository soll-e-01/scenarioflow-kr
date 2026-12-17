"""미국 1차 비교 공통 설정과 계산.

설정값은 사전 등록 문서(docs/preregistration_us_stage1.md)와 같아야 한다.
바꾸려면 그 문서의 변경 기록에 먼저 남긴다.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / "third_party" / "ScenarioFlow"
RUNS = ROOT / "runs" / "us_stage1"
RESULTS = ROOT / "results" / "us_stage1"
if str(UPSTREAM / "src") not in sys.path:
    sys.path.insert(0, str(UPSTREAM / "src"))

HISTORY_LEN = 30
FUTURE_LEN = 30
TEST_START = 4511  # 2017-12-08
VAL_SIZE = 441
IV_COUNT = 25
HORIZONS = (1, 5, 30)
ALPHAS = (0.05, 0.025, 0.01)
PRIMARY_ALPHA = 0.05
PRIMARY_HORIZON = 30
N_SAMPLES = 1000
SAMPLE_SEED = 2001

# 윈도우 시작 인덱스. 평가 시점 = 시작 + 29, 예측 기간 = 시작 + 30 ~ 시작 + 59.
# 판정은 10거래일 간격(A10·B10). 5거래일 간격(A5·B5)은 먼저 만든 기준 모델 경로용이며,
# 10거래일 간격 창은 5거래일 간격 창의 한 칸 건너 하나와 같다.
PERIODS = {
    "A5": np.arange(4010, 4451, 5),  # 검증 구간, 5거래일 간격 89창
    "B5": np.arange(4481, 5762, 5),  # 미래 첫날 2017-12-08 이후, 5거래일 간격 257창
    "A10": np.arange(4010, 4451, 10),  # 검증 구간, 10거래일 간격 45창
    "B10": np.arange(4481, 5762, 10),  # 본 평가, 10거래일 간격 129창
}
PRIMARY_PERIOD = "B10"
CALIBRATION_PERIOD = "A10"
SPACING = 10  # 거래일
BOOT_BLOCK = 60 // SPACING  # 60거래일 = 6창
NW_LAG = FUTURE_LEN // SPACING - 1  # 미래 구간이 겹치는 창 수 = 2
NONOVERLAP_STEP = FUTURE_LEN // SPACING  # 30거래일 간격 = 3창

BLOCK_KWARGS = dict(
    history_len=HISTORY_LEN,
    future_len=FUTURE_LEN,
    iv_count=IV_COUNT,
    positive_level_policy="reference_based",
    iv_transform="bounded_logit",
    iv_lower_bound=1e-4,
    iv_upper_bound=1.0,
)

FACTORS = (
    "factor:spx",
    "factor:usdcad",
    "factor:usdjpy",
    "factor:dxy",
    "factor:copper",
    "factor:wheat",
    "factor:crude_oil",
    "factor:us2y",
    "factor:us10y",
    "factor:aaa_oas",
    "factor:bbb_oas",
    "factor:nikkei",
    "factor:gold",
    "factor:vix",
)
F = {name.removeprefix("factor:"): i for i, name in enumerate(FACTORS)}

RELEASED_CHECKPOINT = UPSTREAM / "artifacts/cache/models/core/stage2/best_model.pt"
TRAIN_SEEDS = (1001, 1002, 1003)
BASELINES = ("filtered_hs", "historical_sim", "garch_ccc")


def checkpoint_for(model: str) -> Path:
    if model == "sf_released":
        return RELEASED_CHECKPOINT
    if model.startswith("sf_seed_"):
        seed = model.removeprefix("sf_seed_")
        return RUNS / "models" / f"scenarioflow_seed_{seed}" / "stage2" / "best_model.pt"
    if model.startswith("sf_tail"):  # 꼬리 학습: sf_tail<tag>_seed_<seed>
        tag, seed = model.removeprefix("sf_tail").split("_seed_")
        return RUNS / "models" / f"scenarioflow_tail{tag}_seed_{seed}" / "best_model.pt"
    raise ValueError(f"not a ScenarioFlow model: {model}")


# ---------------------------------------------------------------- 데이터


def load_panel():
    """원 저장소 prepare_panel_blocks와 같은 순서로 패널을 읽고 정리한다."""
    from scenarioflow.data import load_aligned_iv_factor_panel
    from scenarioflow.state import clean_nonpositive_log_level_factors

    panel, columns, dates = load_aligned_iv_factor_panel(data_dir=UPSTREAM / "data")
    panel, _report = clean_nonpositive_log_level_factors(
        panel,
        columns,
        iv_count=IV_COUNT,
        positive_level_policy=BLOCK_KWARGS["positive_level_policy"],
    )
    return panel, columns, dates


def build_block(panel, columns, indices):
    from scenarioflow.state import build_increment_coordinate_block

    return build_increment_coordinate_block(
        panel, columns, np.asarray(indices, dtype=np.int64), **BLOCK_KWARGS
    )


def train_block():
    from scenarioflow.reproduction.panel import prepare_panel_blocks

    _columns, _meta, train, _validation = prepare_panel_blocks(
        data_dir=UPSTREAM / "data",
        test_start=TEST_START,
        val_size=VAL_SIZE,
        **BLOCK_KWARGS,
    )
    return train


# ---------------------------------------------------------------- 포트폴리오


@dataclass(frozen=True)
class Portfolio:
    name: str
    label: str
    w_us: float
    w_jp: float
    w_bond: float
    hedge: float


PRIMARY_PORTFOLIO = "P1_h0"


def _mixes() -> list[Portfolio]:
    out = []
    for code, label, w in (
        ("P1", "연금형", (0.20, 0.35, 0.45)),
        ("P2", "주식형", (0.30, 0.45, 0.25)),
        ("P3", "채권형", (0.10, 0.15, 0.75)),
    ):
        for hedge in (0.0, 0.5, 1.0):
            pct = int(round(hedge * 100))
            out.append(Portfolio(f"{code}_h{pct}", f"{label} 헤지{pct}%", *w, hedge))
    out += [
        Portfolio("US", "국내주식(S&P 500)", 1.0, 0.0, 0.0, 0.0),
        Portfolio("JP_h0", "해외주식 헤지0%", 0.0, 1.0, 0.0, 0.0),
        Portfolio("JP_h100", "해외주식 헤지100%", 0.0, 1.0, 0.0, 1.0),
        Portfolio("BOND", "미 10년 국채", 0.0, 0.0, 1.0, 0.0),
    ]
    return out


PORTFOLIOS = _mixes()


def bond_duration_convexity(y0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """금리 y0(소수)에서 10년 만기 액면가 채권(반기 이표)의 수정 듀레이션과 볼록성."""
    y = np.asarray(y0, dtype=np.float64)[..., None]
    j = np.arange(1, 21, dtype=np.float64)
    t = j / 2.0
    cash = np.where(j == 20, y / 2.0 + 1.0, y / 2.0)
    disc = (1.0 + y / 2.0) ** (-j)
    price = (cash * disc).sum(-1)
    d_price = -(cash * t * disc / (1.0 + y / 2.0)).sum(-1)
    d2_price = (cash * t * (t + 0.5) * disc / (1.0 + y / 2.0) ** 2).sum(-1)
    return -d_price / price, d2_price / price


def asset_returns(levels: np.ndarray, origin: np.ndarray, horizon: int):
    """levels (W, ..., 14) 보유기간 끝 시점 요인 수준, origin (W, 14) 평가 시점 수준.

    반환: 국내주식, 해외주식(헤지 없음), 헤지 손익(원금 1당), 채권 수익률.
    """
    lev = np.asarray(levels, dtype=np.float64)
    org = np.asarray(origin, dtype=np.float64)
    org = org.reshape(org.shape[0], *([1] * (lev.ndim - 2)), org.shape[1])
    us = lev[..., F["spx"]] / org[..., F["spx"]] - 1.0
    fx_ratio = org[..., F["usdjpy"]] / lev[..., F["usdjpy"]]  # X0 / Xh
    jp_unhedged = lev[..., F["nikkei"]] / org[..., F["nikkei"]] * fx_ratio - 1.0
    hedge_pnl = 1.0 - fx_ratio
    y0 = org[..., F["us10y"]] / 100.0
    dy = (lev[..., F["us10y"]] - org[..., F["us10y"]]) / 100.0
    dur, conv = bond_duration_convexity(y0)
    bond = -dur * dy + 0.5 * conv * dy**2 + y0 * horizon / 252.0
    return us, jp_unhedged, hedge_pnl, bond


def portfolio_return(p: Portfolio, us, jp_unhedged, hedge_pnl, bond) -> np.ndarray:
    return p.w_us * us + p.w_jp * (jp_unhedged + p.hedge * hedge_pnl) + p.w_bond * bond


# ---------------------------------------------------------------- 채점


def var_es(sorted_samples: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """오름차순 표본에서 k = α·N번째 값(VaR)과 하위 k개 평균(ES)."""
    k = int(round(alpha * sorted_samples.shape[-1]))
    return sorted_samples[..., k - 1], sorted_samples[..., :k].mean(-1)


def enforce_negative(v: np.ndarray, e: np.ndarray):
    """FZ0 정의역(e ≤ v < 0)으로 옮기고, 옮긴 예측을 표시한다."""
    v2 = np.minimum(v, -1e-6)
    e2 = np.minimum(e, v2)
    return v2, e2, (v2 != v) | (e2 != e)


def fz0(x, v, e, alpha):
    hit = (x <= v).astype(np.float64)
    return -hit * (v - x) / (alpha * e) + v / e + np.log(-e) - 1.0


def acerbi_szekely(x, v, e, alpha, w=2.0):
    """Tail-GAN 논문 식 (7). 성립 범위: w·v ≤ e ≤ v ≤ 0."""
    hit = (x <= v).astype(np.float64)
    return (w / 2.0) * (hit - alpha) * (x**2 - v**2) + hit * e * (v - x) + alpha * e * (e / 2.0 - v)


def crps_from_sorted(sorted_samples: np.ndarray, x: np.ndarray) -> np.ndarray:
    n = sorted_samples.shape[-1]
    term1 = np.abs(sorted_samples - x[..., None]).mean(-1)
    i = np.arange(1, n + 1, dtype=np.float64)
    term2 = ((2.0 * i - n - 1.0) * sorted_samples).sum(-1) / n**2
    return term1 - term2


# ---------------------------------------------------------------- 추론


def circular_block_bootstrap_ci(d, block=BOOT_BLOCK, reps=10_000, seed=0, level=0.95):
    d = np.asarray(d, dtype=np.float64)
    n = d.shape[0]
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(reps, n_blocks))
    idx = ((starts[..., None] + np.arange(block)) % n).reshape(reps, -1)[:, :n]
    means = d[idx].mean(1)
    tail = (1.0 - level) / 2.0
    lo, hi = np.quantile(means, [tail, 1.0 - tail])
    return float(lo), float(hi)


def newey_west_t(d, lag=NW_LAG):
    d = np.asarray(d, dtype=np.float64)
    n = d.shape[0]
    u = d - d.mean()
    s = u @ u / n
    for k in range(1, lag + 1):
        s += 2.0 * (1.0 - k / (lag + 1.0)) * (u[k:] @ u[:-k]) / n
    se = np.sqrt(s / n)
    return float(d.mean() / se) if se > 0 else float("nan")


def nonoverlap_t(d, step=NONOVERLAP_STEP):
    """30거래일 간격으로 골라 미래 구간이 겹치지 않는 표본."""
    from scipy import stats

    sub = np.asarray(d, dtype=np.float64)[::step]
    res = stats.ttest_1samp(sub, 0.0)
    return float(res.statistic), float(res.pvalue), int(sub.shape[0])


def decide(ci: tuple[float, float], seed_means: list[float]) -> str:
    lo, hi = ci
    if hi < 0 and all(m < 0 for m in seed_means):
        return "ScenarioFlow 우위"
    if lo > 0 and all(m > 0 for m in seed_means):
        return "FHS 우위"
    if hi < 0 or lo > 0:
        return "시드 의존"
    return "구분 불가"
