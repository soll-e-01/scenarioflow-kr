"""결과 문서용 팬 차트. 평가 시점 두 곳에서 연금형 포트폴리오(P1 환헤지 0%)의 앞으로 30거래일 누적 수익률 분포.

- 시점: 2021년 평가 시점 중 VIX가 가장 낮은 날(평온기), 2020-02-03(코로나 급락 직전)
- 모델: ScenarioFlow 재학습 시드(시드마다 1,000개, 합쳐서 그림), FHS(1,000개)
- 채점용 시나리오(decks)는 보유기간 1·5·30일만 저장하므로, 그림용으로 매일 경로를 따로 생성함.
  모델과 설정은 채점과 같고 난수만 다름

사용 (프로젝트 루트에서):
  third_party/ScenarioFlow/.venv/bin/python experiments/us_stage1/fan_chart.py
출력: docs/figures/fan_chart.png. 생성한 경로는 runs/us_stage1/fan/ 에 보관하고 다시 쓰지 않음
"""

from __future__ import annotations

import argparse
import json

import numpy as np

import common as C
import evaluate as E
import generate as G
from figures import (AXIS, FHS_COLOR, GRID, HAIR, INK, INK2, LINE, PX, RING, SF_COLOR, SURFACE, clean_axes,
                     minus, pct, setup_style)

FAN_DIR = C.RUNS / "fan"
SHOCK_DATE = "2020-02-03"
FULL = tuple(range(1, C.FUTURE_LEN + 1))


def pick_windows() -> list[tuple[str, int, str]]:
    deck = E.load_deck("filtered_hs", "B10")
    dates = deck["dates"]
    vix = deck["origin"][:, C.F["vix"]]
    in_2021 = np.flatnonzero(np.char.startswith(dates.astype(str), "2021"))
    calm = int(in_2021[np.argmin(vix[in_2021])])
    shock = int(np.flatnonzero(dates == SHOCK_DATE)[0])
    starts = C.PERIODS["B10"]
    return [
        (f"{dates[calm]}  평온기 (2021년 평가 시점 중 VIX 최저, {vix[calm]:.1f})", int(starts[calm]), str(dates[calm])),
        (f"{dates[shock]}  코로나 급락 직전 (VIX {vix[shock]:.1f})", int(starts[shock]), str(dates[shock])),
    ]


def full_paths(model: str, block, samples: int, seed: int, device: str) -> np.ndarray:
    """(시점, 시나리오, 30일, 요인 14개) 수준. generate.py의 생성 함수를 매일 수준을 받도록 불러 씀."""
    saved = C.HORIZONS
    C.HORIZONS = FULL
    try:
        if model.startswith("sf_"):
            return G.sf_generate(model, block, samples, seed, device, window_batch=8, chunk_size=64)
        return G.baseline_generate(model, C.train_block(), block, samples, seed, window_batch=8)
    finally:
        C.HORIZONS = saved


def portfolio_paths(levels: np.ndarray, origin: np.ndarray) -> np.ndarray:
    """수준 (W, N, 30, 14) → P1 환헤지 0% 누적 수익률 (W, N, 30)."""
    p = next(p for p in C.PORTFOLIOS if p.name == C.PRIMARY_PORTFOLIO)
    days = [C.portfolio_return(p, *C.asset_returns(levels[:, :, d - 1, :], origin, d)) for d in FULL]
    return np.stack(days, axis=-1)


def actual_paths(block, fpos) -> tuple[np.ndarray, np.ndarray]:
    """실제 경로. 과거 30거래일(평가 시점 = 0%로 맞춤)과 이후 30거래일 누적 수익률."""
    p = next(p for p in C.PORTFOLIOS if p.name == C.PRIMARY_PORTFOLIO)
    hist = block.history_state[:, :, fpos].astype(np.float64)
    fut = block.future_state[:, :, fpos].astype(np.float64)
    origin = hist[:, -1]
    first = hist[:, 0]
    value = np.stack([1 + C.portfolio_return(p, *C.asset_returns(hist[:, j], first, j))
                      for j in range(hist.shape[1])], axis=-1)
    past = value / value[:, -1:] - 1
    future = np.stack([C.portfolio_return(p, *C.asset_returns(fut[:, d - 1], origin, d)) for d in FULL], axis=-1)
    return past, future


def build(args) -> dict:
    windows = pick_windows()
    starts = np.asarray([w[1] for w in windows], dtype=np.int64)
    panel, columns, _dates = C.load_panel()
    block = C.build_block(panel, columns, starts)
    fpos = G._factor_positions([s.name for s in block.specs])
    origin = block.history_state[:, -1][:, fpos].astype(np.float64)
    FAN_DIR.mkdir(parents=True, exist_ok=True)
    models = [m for m in E.SF_SEEDS if C.checkpoint_for(m).exists()] + ["filtered_hs"]
    paths = {}
    for m in models:
        cache = FAN_DIR / f"{m}.npz"
        if cache.exists():
            z = np.load(cache)
            if np.array_equal(z["window_indices"], starts):
                paths[m] = z["portfolio"]
                continue
        levels = full_paths(m, block, args.samples, C.SAMPLE_SEED, args.device)
        paths[m] = portfolio_paths(levels, origin)
        np.savez_compressed(cache, portfolio=paths[m], window_indices=starts)
        print(json.dumps({"model": m, "saved": str(cache)}), flush=True)
    past, future = actual_paths(block, fpos)
    sf = np.concatenate([paths[m] for m in models if m.startswith("sf_")], axis=1)
    n_seeds = sum(m.startswith("sf_") for m in models)
    return {"windows": windows, "past": past, "future": future, "sf": sf, "fhs": paths["filtered_hs"],
            "n_seeds": n_seeds}


def spread_labels(ys: list[float], gap: float) -> list[float]:
    order = np.argsort(ys)
    out = np.asarray(ys, dtype=float)
    for a, b in zip(order[:-1], order[1:]):
        if out[b] - out[a] < gap:
            mid = (out[a] + out[b]) / 2
            out[a], out[b] = mid - gap / 2, mid + gap / 2
    return out.tolist()


def draw(data: dict) -> dict:
    import matplotlib.pyplot as plt
    from matplotlib.legend_handler import HandlerTuple
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import FuncFormatter, MultipleLocator

    setup_style()
    days_past = np.arange(-C.HISTORY_LEN + 1, 1)
    days_future = np.arange(0, C.FUTURE_LEN + 1)
    fig, axes = plt.subplots(2, 2, figsize=(8, 6.8), dpi=200, sharex=True)
    fig.subplots_adjust(left=0.085, right=0.975, top=0.755, bottom=0.075, hspace=0.5, wspace=0.1)
    cols = [("sf", SF_COLOR, f"ScenarioFlow · 재학습 시드 {data['n_seeds']}개, 시나리오 {data['sf'].shape[1]:,}개"),
            ("fhs", FHS_COLOR, f"FHS · 시나리오 {data['fhs'].shape[1]:,}개")]
    summary = []
    for r, (row_title, _s, _d) in enumerate(data["windows"]):
        past = data["past"][r] * 100
        real = np.concatenate([[0.0], data["future"][r] * 100])
        stats, lo_all, hi_all = [], [past.min(), real.min()], [past.max(), real.max()]
        for key, _color, _title in cols:
            x = data[key][r] * 100  # (N, 30)
            x0 = np.concatenate([np.zeros((x.shape[0], 1)), x], axis=1)
            q = np.percentile(x0, [5, 25, 50, 75, 95], axis=0)
            var30 = float(np.sort(x[:, -1])[int(round(C.PRIMARY_ALPHA * x.shape[0])) - 1])
            stats.append((q, var30))
            lo_all += [q[0].min(), var30]
            hi_all.append(q[4].max())
        lo, hi = min(lo_all), max(hi_all)
        span = hi - lo
        for c, ((key, color, col_title), (q, var30)) in enumerate(zip(cols, stats)):
            ax = axes[r, c]
            clean_axes(ax)
            ax.spines["bottom"].set_bounds(-C.HISTORY_LEN + 1, C.FUTURE_LEN)
            ax.grid(axis="y", color=GRID, linewidth=HAIR)
            ax.set_axisbelow(True)
            ax.axhline(0, color=AXIS, linewidth=HAIR, zorder=1)
            ax.axvline(0, color=INK2, linewidth=1.5 * PX, dashes=(4, 2.7), alpha=0.7, zorder=1)
            ax.fill_between(days_future, q[0], q[4], color=color, alpha=0.13, linewidth=0, zorder=2)
            ax.fill_between(days_future, q[1], q[3], color=color, alpha=0.28, linewidth=0, zorder=2)
            ax.plot(days_future, q[2], color=color, linewidth=LINE, solid_capstyle="round", zorder=3)
            ax.plot(days_past, past, color=INK, linewidth=LINE, solid_joinstyle="round", zorder=4)
            ax.plot(days_future, real, color=INK, linewidth=LINE, solid_joinstyle="round", zorder=4)
            ax.scatter([30], [var30], s=(8 * PX) ** 2, color=color, edgecolors=SURFACE, linewidths=RING, zorder=5)
            ax.scatter([30], [real[-1]], s=(8 * PX) ** 2, color=INK, edgecolors=SURFACE, linewidths=RING, zorder=5)
            ax.set_ylim(lo - 0.08 * span, hi + 0.14 * span)
            ax.set_xlim(-C.HISTORY_LEN + 1, C.FUTURE_LEN + 16)
            ax.yaxis.set_major_formatter(FuncFormatter(pct))
            ax.yaxis.set_major_locator(MultipleLocator(5))
            y_var, y_real = spread_labels([var30, real[-1]], gap=0.085 * span)
            ax.text(32, y_var, minus(f"VaR {var30:.1f}%"), ha="left", va="center", fontsize=8, color=INK)
            ax.text(32, y_real, minus(f"실제 {real[-1]:.1f}%"), ha="left", va="center", fontsize=8, color=INK2)
            ax.set_title(col_title, loc="left", pad=6, fontsize=9)
            if c == 1:
                ax.tick_params(axis="y", labelleft=False)
            summary.append({"row": r, "model": key, "var30": round(var30, 2), "real30": round(float(real[-1]), 2),
                            "q05": round(float(q[0][-1]), 2), "q95": round(float(q[4][-1]), 2)})
        pos = axes[r, 0].get_position()
        fig.text(pos.x0, pos.y1 + 0.047, row_title, fontsize=10, color=INK, weight="bold")
    for ax in axes[1]:
        ax.set_xticks([-29, -20, -10, 0, 10, 20, 30], ["−29", "−20", "−10", "0", "10", "20", "30"])
        ax.set_xlabel("평가 시점 기준 거래일", fontsize=8.5)
    for ax in axes.ravel():
        ax.text(0.6, 1, "평가 시점", transform=ax.get_xaxis_transform(), ha="left", va="top", fontsize=7.5, color=INK2)

    fig.text(0.085, 0.962, "평가 시점에서 본 앞으로 30거래일: 연금형 포트폴리오 누적 수익률", fontsize=12, color=INK, weight="bold")
    fig.text(0.085, 0.931, "검은 선은 실제 경로(평가 시점 = 0%). 띠는 시나리오의 5~95%, 25~75% 구간. 점은 30거래일째 5% VaR와 실제 수익률",
             fontsize=8.5, color=INK2)
    band_o = (Patch(color=SF_COLOR, alpha=0.13, linewidth=0), Patch(color=FHS_COLOR, alpha=0.13, linewidth=0))
    band_i = (Patch(color=SF_COLOR, alpha=0.28, linewidth=0), Patch(color=FHS_COLOR, alpha=0.28, linewidth=0))
    med = (Line2D([], [], color=SF_COLOR, linewidth=LINE), Line2D([], [], color=FHS_COLOR, linewidth=LINE))
    handles = [Line2D([], [], color=INK, linewidth=LINE), band_o, band_i, med]
    fig.legend(handles, ["실제 경로", "5~95% 구간", "25~75% 구간", "중앙값"], loc="upper left",
               bbox_to_anchor=(0.078, 0.912), ncol=4, fontsize=8.5, labelcolor=INK2, handlelength=2.4,
               columnspacing=1.6, handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)})
    path = C.ROOT / "docs" / "figures" / "fan_chart.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return {"path": str(path), "summary": summary}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=C.N_SAMPLES)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.device == "cpu":
        import torch
        torch.set_num_threads(args.threads)
    data = build(args)
    print(json.dumps({"windows": data["windows"]}, ensure_ascii=False))
    print(json.dumps(draw(data), ensure_ascii=False))


if __name__ == "__main__":
    main()
