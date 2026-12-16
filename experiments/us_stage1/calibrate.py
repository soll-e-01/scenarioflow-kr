"""2단계 단순 보정 (사전 등록 8절). 고정형과 갱신형.

시나리오 수익률을 평가 시점마다 중앙값 m 기준으로 c배 늘린다: x → m + c(x − m).
VaR·ES는 순서를 지키는 선형 변환이라 v → m + c(v − m), e → m + c(e − m)로 바로 계산한다.

- 고정형: c는 0.50~3.00(0.05 간격)에서 검증 구간(A10)의 FZ0 평균이 가장 낮은 값.
- 갱신형: 테스트 구간(B10)의 예측 시점마다, 그때까지 예측 기간이 끝난 시점(A10 전체와 끝난 B10 시점)만으로 c를 다시 고른다.
  윈도우 시작 인덱스가 s이면 예측 시점은 s+29, 예측 기간은 s+30 ~ s+59. 시점 j가 시점 i에서 끝나 있으려면 s_j ≤ s_i − 30.
- c는 모델·포트폴리오·보유기간·α마다 따로 고른다. 주 지표는 P1 환헤지 0%, 30거래일, 5%.
- ScenarioFlow 재학습 시드 3개와 FHS에 같은 방식을 쓰고, 7절과 같은 규칙으로 판정한다.

사용 (프로젝트 루트에서):
  third_party/ScenarioFlow/.venv/bin/python experiments/us_stage1/calibrate.py
출력: results/us_stage1/calibration/summary.md 와 표(csv)
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

import common as C
import evaluate as E

GRID = np.round(np.arange(0.50, 3.0 + 1e-9, 0.05), 2)
GAP = C.FUTURE_LEN // C.SPACING  # 예측 기간이 아직 안 끝난 직전 시점 수 = 3
METHODS = ("보정 전", "고정형", "갱신형")


def tail_inputs(deck, p, k, h, alpha):
    """평가 시점별 VaR, ES, 시나리오 중앙값, 실현 수익률."""
    sim = C.asset_returns(deck["levels"][:, :, k, :], deck["origin"], h)
    real = C.asset_returns(deck["realized"][:, k, :], deck["origin"], h)
    xs = np.sort(C.portfolio_return(p, *sim), axis=-1)
    xr = C.portfolio_return(p, *real)
    v, e = C.var_es(xs, alpha)
    return v, e, np.median(xs, axis=-1), xr


def scaled_scores(v, e, m, xr, alpha, c):
    """c 모양 (n_c, 1) 또는 (W,). 반환: FZ0, VaR 초과 여부 (모양은 c와 시점 수에 맞춤)."""
    vc = m + c * (v - m)
    ec = m + c * (e - m)
    v2, e2, _ = C.enforce_negative(vc, ec)
    return C.fz0(xr, v2, e2, alpha), (xr <= vc).astype(np.float64)


def choose_fixed(score_a):
    return float(GRID[np.argmin(score_a.mean(axis=1))])


def choose_updating(score_a, score_b):
    """시점 i마다 A10 전체 + B10의 0..i−GAP 시점으로 고른 c."""
    sum_a, n_a = score_a.sum(axis=1), score_a.shape[1]
    cum_b = np.cumsum(score_b, axis=1)
    out = np.empty(score_b.shape[1])
    for i in range(score_b.shape[1]):
        j = i - GAP
        total = sum_a + (cum_b[:, j] if j >= 0 else 0.0)
        out[i] = GRID[np.argmin(total / (n_a + max(j + 1, 0)))]
    return out


def calibrate_model(deck_a, deck_b):
    """모델 하나의 (포트폴리오, 보유기간, α)별, 방법별 시점 점수와 고른 c."""
    res = {}
    grid = GRID[:, None]
    for k, h in enumerate(C.HORIZONS):
        for p in C.PORTFOLIOS:
            for a in C.ALPHAS:
                va, ea, ma, xa = tail_inputs(deck_a, p, k, h, a)
                vb, eb, mb, xb = tail_inputs(deck_b, p, k, h, a)
                sa, _ = scaled_scores(va, ea, ma, xa, a, grid)
                sb, _ = scaled_scores(vb, eb, mb, xb, a, grid)
                c_fixed = choose_fixed(sa)
                c_upd = choose_updating(sa, sb)
                out = {}
                for method, c in (("보정 전", 1.0), ("고정형", c_fixed), ("갱신형", c_upd)):
                    fz, hit = scaled_scores(vb, eb, mb, xb, a, c)
                    out[method] = {"fz0": fz, "hit": hit}
                res[(p.name, h, a)] = {"scores": out, "c_fixed": c_fixed, "c_updating": c_upd}
    return res


def compare(res, seeds, key, method, base=E.BASE):
    base_s = res[base][key]["scores"][method]["fz0"]
    diffs = [res[m][key]["scores"][method]["fz0"] - base_s for m in seeds]
    d = np.mean(diffs, axis=0)
    lo, hi = C.circular_block_bootstrap_ci(d)
    t, pval, n_no = C.nonoverlap_t(d)
    seed_means = [float(x.mean()) for x in diffs]
    return {
        "mean_diff": float(d.mean()), "ci_lo": lo, "ci_hi": hi, "nw_t": C.newey_west_t(d),
        "nonoverlap_t": t, "nonoverlap_p": pval, "nonoverlap_n": n_no,
        "seed_means": seed_means, "verdict": C.decide((lo, hi), seed_means),
    }


def fmt(x, nd=4):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="*", default=E.SF_SEEDS + [E.BASE])
    args = parser.parse_args()

    decks = {}
    for m in args.models:
        a, b = E.load_deck(m, "A10"), E.load_deck(m, "B10")
        if a is None or b is None:
            raise SystemExit(f"{m}: A10 또는 B10 경로가 없음 (gpu_queue.sh가 만들 때까지 기다림)")
        decks[m] = (a, b)
    ref_b = decks[E.BASE][1]
    for m, (_, b) in decks.items():
        if not np.array_equal(b["realized"], ref_b["realized"]):
            raise SystemExit(f"{m}: B10 실현값이 FHS와 다름")

    res = {m: calibrate_model(a, b) for m, (a, b) in decks.items()}
    seeds = [m for m in E.SF_SEEDS if m in res]
    key = (C.PRIMARY_PORTFOLIO, C.PRIMARY_HORIZON, C.PRIMARY_ALPHA)
    out_dir = C.RESULTS / "calibration"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for m, r in res.items():
        for (pname, h, a), item in r.items():
            for method in METHODS:
                s = item["scores"][method]
                c = 1.0 if method == "보정 전" else item["c_fixed"] if method == "고정형" else float(np.median(item["c_updating"]))
                rows.append({"model": m, "method": method, "portfolio": pname, "horizon": h, "alpha": a,
                             "c": c, "mean_fz0": float(s["fz0"].mean()), "hit_rate": float(s["hit"].mean())})
    pd.DataFrame(rows).to_csv(out_dir / "model_scores.csv", index=False)

    comp_rows = []
    if seeds:
        for (pname, h, a) in res[E.BASE]:
            for method in METHODS:
                r = compare(res, seeds, (pname, h, a), method)
                comp_rows.append({"portfolio": pname, "horizon": h, "alpha": a, "method": method,
                                  **{k: v for k, v in r.items() if k != "seed_means"},
                                  "seed_means": ";".join(f"{x:.4f}" for x in r["seed_means"])})
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(out_dir / "comparisons.csv", index=False)

    lines = ["# 2단계 단순 보정 결과 (사전 등록 8절, 탐색적)", "",
             "시나리오 수익률을 평가 시점마다 중앙값 기준으로 c배 늘림. c는 검증 구간(고정형) 또는 "
             "그때까지 예측 기간이 끝난 시점(갱신형)에서 FZ0 평균이 가장 낮은 값. 평가는 테스트 구간 129개 시점.", "",
             "## 주 지표: 연금형(P1, 환헤지 0%), 보유기간 30거래일, 5%", "",
             "| 모델 | 고정형 c | 갱신형 c (처음 → 끝, 범위) | FZ0 보정 전 | 고정형 | 갱신형 | 초과율 보정 전 | 고정형 | 갱신형 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for m, r in res.items():
        item = r[key]
        cu = item["c_updating"]
        sc = item["scores"]
        lines.append(
            f"| {E.LABEL[m]} | {item['c_fixed']:.2f} | {cu[0]:.2f} → {cu[-1]:.2f} ({cu.min():.2f}~{cu.max():.2f}) | "
            + " | ".join(fmt(float(sc[x]["fz0"].mean())) for x in METHODS) + " | "
            + " | ".join(fmt(float(sc[x]["hit"].mean()), 3) for x in METHODS) + " |"
        )
    if seeds:
        lines += ["", f"## 판정 (ScenarioFlow 재학습 시드 {len(seeds)}개 평균 − FHS, 같은 방식으로 보정)", "",
                  "| 방법 | 평균 차이 | 95% 신뢰구간 | 시드별 평균 차이 | Newey–West t | 판정 |", "|---|---|---|---|---|---|"]
        for method in METHODS:
            r = compare(res, seeds, key, method)
            verdict = r["verdict"] if len(seeds) == len(E.SF_SEEDS) else f"보류 (시드 {len(seeds)}/3)"
            lines.append(f"| {method} | {fmt(r['mean_diff'])} | [{fmt(r['ci_lo'])}, {fmt(r['ci_hi'])}] | "
                         + ", ".join(fmt(x) for x in r["seed_means"]) + f" | {fmt(r['nw_t'], 2)} | {verdict} |")
        for method in ("고정형", "갱신형"):
            hits = np.mean([res[m][key]["scores"][method]["hit"] for m in seeds], axis=0)
            lo, hi = C.circular_block_bootstrap_ci(hits)
            lines.append(f"- {method} 보정 뒤 ScenarioFlow 5% VaR 초과율 {fmt(float(hits.mean()), 3)}, "
                         f"95% 신뢰구간 [{fmt(lo, 3)}, {fmt(hi, 3)}]")
    lines += ["", "표 전체: `model_scores.csv`(모델·방법별), `comparisons.csv`(포트폴리오·보유기간·α·방법별 판정)."]
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
