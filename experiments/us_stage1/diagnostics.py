"""사후 진단 (사전 등록 밖): 시나리오 분포의 중심과 폭이 실제와 맞는지.

주 지표와 같은 대상(P1 환헤지 0%, 보유기간 30거래일)에서 모델별로
- 시나리오 중앙값의 평균과 실제 수익률 평균
- PIT 평균: 실제 수익률보다 낮은 시나리오 비율. 치우침이 없으면 0.5 근처
- 5~95% 폭의 중앙값, 5% VaR 중앙값
- 자산별 시나리오 중앙값 평균(국내주식, 해외주식 환헤지 없음, 채권)

사용 (프로젝트 루트에서):
  third_party/ScenarioFlow/.venv/bin/python experiments/us_stage1/diagnostics.py --period B10
출력: results/us_stage1/<구간>/diagnostics.csv
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

import common as C
import evaluate as E


def diagnose(deck) -> dict:
    p = next(p for p in C.PORTFOLIOS if p.name == C.PRIMARY_PORTFOLIO)
    k = C.HORIZONS.index(C.PRIMARY_HORIZON)
    sim = C.asset_returns(deck["levels"][:, :, k, :], deck["origin"], C.PRIMARY_HORIZON)
    real = C.asset_returns(deck["realized"][:, k, :], deck["origin"], C.PRIMARY_HORIZON)
    xs = np.sort(C.portfolio_return(p, *sim), axis=-1)
    xr = C.portfolio_return(p, *real)
    n = xs.shape[-1]
    q05, q50, q95 = (xs[:, int(round(q * n)) - 1] for q in (0.05, 0.50, 0.95))
    pit = (xs < xr[:, None]).mean(-1)
    us, jp, _hedge, bond = sim
    return {
        "시나리오 중앙값 평균(%)": 100 * q50.mean(),
        "실제 평균(%)": 100 * xr.mean(),
        "PIT 평균": pit.mean(),
        "PIT 0.95 초과 비율": (pit > 0.95).mean(),
        "5~95% 폭 중앙값(%p)": 100 * np.median(q95 - q05),
        "5% VaR 중앙값(%)": 100 * np.median(q05),
        "국내주식 중앙값 평균(%)": 100 * np.median(us, axis=-1).mean(),
        "해외주식 중앙값 평균(%)": 100 * np.median(jp, axis=-1).mean(),
        "채권 중앙값 평균(%)": 100 * np.median(bond, axis=-1).mean(),
        "시점 수": int(xr.shape[0]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--period", default="B10", choices=["B10", "A10"])
    args = parser.parse_args()
    rows = []
    for m in E.SF_SEEDS + E.OTHER_MODELS:
        deck = E.load_deck(m, args.period)
        if deck is None:
            continue
        rows.append({"모델": E.LABEL[m], **diagnose(deck)})
    df = pd.DataFrame(rows)
    out = C.RESULTS / args.period / "diagnostics.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(df.round(3).to_string(index=False))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
