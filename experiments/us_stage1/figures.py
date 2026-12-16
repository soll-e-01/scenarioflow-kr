"""결과 문서용 그림. 테스트 구간(B10), 주 지표(P1 환헤지 0%, 보유기간 30거래일, 5%).

1. var_timeseries.png: 실현 30거래일 수익률과 모델별 5% VaR. x축은 예측 기간이 끝나는 날
2. subperiod_diff.png: 하위 구간별 FZ0 점수 차이(ScenarioFlow − FHS)와 95% 신뢰구간

사용 (프로젝트 루트에서, evaluate.py --period B10 다음에):
  third_party/ScenarioFlow/.venv/bin/python experiments/us_stage1/figures.py
출력: docs/figures/
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MultipleLocator

import common as C
import evaluate as E
from calibrate import tail_inputs

OUT = C.ROOT / "docs" / "figures"

# 밝은 배경 기준 색
SURFACE = "#ffffff"
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
REALIZED = "#a3a3a3"
SF_COLOR = "#257de0"
FHS_COLOR = "#f47230"
SEED_DOT = "#8c8c8c"

PX = 72 / 96  # 화면 px → pt
LINE = 2 * PX
HAIR = 1 * PX
DOT = (8 * PX) ** 2
RING = 2 * PX

EVENTS = [("2018-02-05", "VIX 급등"), ("2020-03-16", "코로나 급락"), ("2022-06-13", "금리 급등")]
SUBSET_LABEL = {
    "전체": "테스트 구간 전체",
    "2018년": "2018년",
    "2020-02~06": "2020년 2~6월",
    "2022년": "2022년",
    "평가 시점 VIX ≥ 25": "평가 시점 VIX 25 이상",
    "예측 시점 VIX ≥ 25": "평가 시점 VIX 25 이상",
}


def setup_style() -> None:
    family = "sans-serif"
    for path in ("/System/Library/Fonts/AppleSDGothicNeo.ttc",
                 "/System/Library/Fonts/Supplemental/AppleGothic.ttf"):
        try:
            font_manager.fontManager.addfont(path)
            family = font_manager.FontProperties(fname=path).get_name()
            break
        except (FileNotFoundError, RuntimeError):
            continue
    families = [family]
    try:  # 한글 글꼴에 없는 빼기 기호(−)를 채울 대체 글꼴
        font_manager.fontManager.addfont("/System/Library/Fonts/Supplemental/Arial.ttf")
        families.append("Arial")
    except (FileNotFoundError, RuntimeError):
        pass
    plt.rcParams.update({
        "font.family": families,
        "font.size": 9,
        "axes.unicode_minus": False,
        "axes.edgecolor": AXIS,
        "axes.linewidth": HAIR,
        "axes.labelcolor": INK2,
        "axes.titlesize": 9.5,
        "axes.titlecolor": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.major.width": HAIR,
        "ytick.major.size": 0,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "legend.frameon": False,
    })


def minus(s: str) -> str:
    return s.replace("-", "−")


def pct(x, _pos=None) -> str:
    return minus(f"{x:.0f}%")


def clean_axes(ax, left=False) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_visible(left)


# ---------------------------------------------------------------- 1. 시계열


def primary_inputs(model: str):
    deck = E.load_deck(model, "B10")
    if deck is None:
        return None
    p = next(p for p in C.PORTFOLIOS if p.name == C.PRIMARY_PORTFOLIO)
    k = C.HORIZONS.index(C.PRIMARY_HORIZON)
    v, _e, _m, xr = tail_inputs(deck, p, k, C.PRIMARY_HORIZON, C.PRIMARY_ALPHA)
    return v * 100, xr * 100


def var_timeseries() -> dict:
    _panel, _cols, dates = C.load_panel()
    end = pd.DatetimeIndex(dates[C.PERIODS["B10"] + C.HISTORY_LEN + C.FUTURE_LEN - 1])

    fhs_v, realized = primary_inputs("filtered_hs")
    seeds = {m: primary_inputs(m) for m in E.SF_SEEDS}
    seeds = {m: r for m, r in seeds.items() if r is not None}
    for m, (_v, xr) in seeds.items():
        if not np.allclose(xr, realized):
            raise SystemExit(f"{m}: 실현값이 FHS와 다름")
    sf_all = np.stack([v for v, _ in seeds.values()])
    sf_mean, sf_lo, sf_hi = sf_all.mean(0), sf_all.min(0), sf_all.max(0)
    n = len(realized)

    fig, axes = plt.subplots(2, 1, figsize=(8, 6.2), sharex=True, sharey=True, dpi=200)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.80, bottom=0.07, hspace=0.32)
    panels = [
        (axes[0], f"ScenarioFlow · 재학습 시드 {len(seeds)}개의 VaR 평균 (띠: 시드 간 범위)", SF_COLOR, sf_mean, (sf_lo, sf_hi)),
        (axes[1], "FHS · 필터링 역사적 시뮬레이션", FHS_COLOR, fhs_v, None),
    ]
    counts = {}
    for ax, title, color, v, band in panels:
        clean_axes(ax)
        ax.grid(axis="y", color=GRID, linewidth=HAIR)
        ax.set_axisbelow(True)
        ax.axhline(0, color=AXIS, linewidth=HAIR, zorder=1)
        for day, _name in EVENTS:
            ax.axvline(pd.Timestamp(day), color=INK2, linewidth=1.5 * PX, dashes=(4, 2.7), alpha=0.55, zorder=1)
        if band is not None:
            ax.fill_between(end, band[0], band[1], color=color, alpha=0.12, linewidth=0, zorder=2)
        ax.plot(end, realized, color=REALIZED, linewidth=LINE, solid_joinstyle="round", solid_capstyle="round", zorder=3)
        ax.plot(end, v, color=color, linewidth=LINE, solid_joinstyle="round", solid_capstyle="round", zorder=4)
        hit = realized <= v
        counts[title] = int(hit.sum())
        ax.scatter(end[hit], realized[hit], s=DOT, color=color, edgecolors=SURFACE, linewidths=RING, zorder=5)
        ax.set_title(title, loc="left", pad=6)
        ax.set_title(f"VaR 선 아래로 떨어진 시점 {hit.sum()}개 / {n}", loc="right", pad=6, color=INK2, fontsize=9)
        ax.yaxis.set_major_formatter(FuncFormatter(pct))
        ax.yaxis.set_major_locator(MultipleLocator(10))
        ax.tick_params(axis="y", pad=2)

    top = axes[0]
    ymax = max(realized.max(), sf_hi.max(), fhs_v.max())
    ymin = min(realized.min(), sf_lo.min(), fhs_v.min())
    top.set_ylim(np.floor(ymin / 5) * 5 - 1, np.ceil(ymax / 5) * 5 + 4)
    for day, name in EVENTS:
        top.annotate(name, (pd.Timestamp(day), 1), xycoords=("data", "axes fraction"), xytext=(3, -2),
                     textcoords="offset points", ha="left", va="top", fontsize=8, color=INK2)
    axes[1].xaxis.set_major_locator(mdates.YearLocator())
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    fig.text(0.075, 0.955, "연금형 포트폴리오의 30거래일 수익률과 5% VaR 예측", fontsize=12, color=INK, weight="bold")
    fig.text(0.075, 0.918,
             f"테스트 구간 {n}개 시점. x축은 예측 기간(30거래일)이 끝나는 날. 목표는 {n}개 중 약 {round(n * 0.05)}개(5%)가 VaR 아래",
             fontsize=8.5, color=INK2)
    dot_sf = Line2D([], [], marker="o", linestyle="", markersize=8 * PX, color=SF_COLOR, markeredgecolor=SURFACE, markeredgewidth=RING)
    dot_fhs = Line2D([], [], marker="o", linestyle="", markersize=8 * PX, color=FHS_COLOR, markeredgecolor=SURFACE, markeredgewidth=RING)
    handles = [
        Line2D([], [], color=REALIZED, linewidth=LINE),
        Line2D([], [], color=SF_COLOR, linewidth=LINE),
        Line2D([], [], color=FHS_COLOR, linewidth=LINE),
        (dot_sf, dot_fhs),
    ]
    labels = ["실현 30거래일 수익률", "ScenarioFlow 5% VaR", "FHS 5% VaR", "VaR 선 아래로 떨어진 시점"]
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.068, 0.900), ncol=4, fontsize=8.5,
               handlelength=1.8, columnspacing=1.6, labelcolor=INK2,
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)})
    path = OUT / "var_timeseries.png"
    fig.savefig(path)
    plt.close(fig)
    return {"path": path, "n": n, "counts": counts, "seeds": len(seeds),
            "sf_median_var": float(np.median(sf_mean)), "fhs_median_var": float(np.median(fhs_v))}


# ---------------------------------------------------------------- 2. 하위 구간


def subperiod_diff() -> dict:
    comp = pd.read_csv(C.RESULTS / "B10" / "comparisons.csv")
    rows = comp[(comp.group == "ScenarioFlow(재학습 시드 평균)") & (comp.portfolio == C.PRIMARY_PORTFOLIO)
                & (comp.horizon == C.PRIMARY_HORIZON) & (comp.alpha == C.PRIMARY_ALPHA)].copy()
    rows["label"] = rows["subset"].map(SUBSET_LABEL).fillna(rows["subset"])
    order = ["테스트 구간 전체", "2018년", "2020년 2~6월", "2022년", "평가 시점 VIX 25 이상"]
    rows = rows.set_index("label").loc[[o for o in order if o in set(rows["label"])]].reset_index()
    seeds = [json.loads(s) for s in rows["seed_means"]]
    k = len(rows)
    y = np.arange(k)[::-1].astype(float)
    y[1:] -= 0.35  # 전체와 하위 구간 사이 간격

    fig, ax = plt.subplots(figsize=(8, 3.9), dpi=200)
    fig.subplots_adjust(left=0.215, right=0.755, top=0.73, bottom=0.20)
    clean_axes(ax)
    ax.spines["bottom"].set_color(AXIS)
    ax.grid(axis="x", color=GRID, linewidth=HAIR)
    ax.set_axisbelow(True)
    lo_all = min(rows.ci_lo.min(), min(min(s) for s in seeds))
    hi_all = max(rows.ci_hi.max(), max(max(s) for s in seeds))
    pad = 0.08 * (hi_all - lo_all)
    ax.set_xlim(lo_all - pad, hi_all + pad)
    ax.set_ylim(y.min() - 0.7, y.max() + 0.7)
    ax.axvline(0, color=INK2, linewidth=1.5 * PX, dashes=(4, 2.7), zorder=1)
    ax.annotate("0 = 차이 없음", (0, 1), xycoords=("data", "axes fraction"), xytext=(4, 2),
                textcoords="offset points", ha="left", va="bottom", fontsize=8, color=INK2)
    ax.axhline((y[0] + y[1]) / 2, color=GRID, linewidth=HAIR, zorder=0)

    for yi, (_, r), sm in zip(y, rows.iterrows(), seeds):
        ax.plot([r.ci_lo, r.ci_hi], [yi, yi], color=SF_COLOR, linewidth=LINE, solid_capstyle="round", zorder=3)
        ax.scatter(sm, [yi] * len(sm), s=(6 * PX) ** 2, facecolors=SURFACE, edgecolors=SEED_DOT,
                   linewidths=1.5 * PX, zorder=4)
        ax.scatter([r.mean_diff], [yi], s=DOT * 1.3, color=SF_COLOR, edgecolors=SURFACE, linewidths=RING, zorder=5)
        ax.text(1.03, yi, minus(f"{r.mean_diff:+.2f}   [{r.ci_lo:.2f}, {r.ci_hi:.2f}]").replace("+", ""),
                transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=8.5, color=INK)

    ax.set_yticks(y, [f"{lab}  ({int(n)})" for lab, n in zip(rows["label"], rows["n"])], fontsize=9, color=INK)
    ax.tick_params(axis="y", length=0, pad=6)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _p: minus(f"{x:g}")))
    ax.set_xlabel("FZ0 점수 차이 (ScenarioFlow − FHS), 낮을수록 ScenarioFlow가 나음", fontsize=8.5, labelpad=6)
    ax.text(1.03, 1.02, "평균  [95% 신뢰구간]", transform=ax.transAxes, ha="left", va="bottom", fontsize=8.5, color=INK2)
    ax.text(-0.01, 1.02, "구간 (시점 수)", transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5, color=INK2)

    n_seeds = len(seeds[0])
    fig.text(0.02, 0.935, "하위 구간별 꼬리위험 점수 차이: ScenarioFlow − FHS", fontsize=12, color=INK, weight="bold")
    handles = [
        Line2D([], [], color=SF_COLOR, linewidth=LINE, marker="o", markersize=8 * PX * 1.14,
               markeredgecolor=SURFACE, markeredgewidth=RING),
        Line2D([], [], linestyle="", marker="o", markersize=6 * PX, markerfacecolor=SURFACE,
               markeredgecolor=SEED_DOT, markeredgewidth=1.5 * PX),
    ]
    fig.legend(handles, [f"시드 {n_seeds}개 평균과 95% 신뢰구간(블록 부트스트랩)", "시드별 평균"],
               loc="upper left", bbox_to_anchor=(0.013, 0.895), ncol=2, fontsize=8.5, labelcolor=INK2,
               handlelength=2.2, columnspacing=1.8)
    path = OUT / "subperiod_diff.png"
    fig.savefig(path)
    plt.close(fig)
    return {"path": path, "rows": k, "seeds": n_seeds}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    setup_style()
    a = var_timeseries()
    b = subperiod_diff()
    print(a)
    print(b)


if __name__ == "__main__":
    main()
