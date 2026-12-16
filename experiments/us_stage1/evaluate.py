"""미국 1차 비교 채점과 판정. 사전 등록: docs/preregistration_us_stage1.md

사용 (프로젝트 루트에서):
  third_party/ScenarioFlow/.venv/bin/python experiments/us_stage1/evaluate.py --period B10
  third_party/ScenarioFlow/.venv/bin/python experiments/us_stage1/evaluate.py --period A10
출력: results/us_stage1/<구간>/summary.md 와 표(csv). 평가 시점별 점수는 runs/us_stage1/eval/.
재학습 시드가 3개 모두 있어야 판정하고, 덜 있으면 중간 결과로 표시한다.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

import common as C

SF_SEEDS = [f"sf_seed_{s}" for s in C.TRAIN_SEEDS]
OTHER_MODELS = ["sf_released", "filtered_hs", "historical_sim", "garch_ccc"]
BASE = "filtered_hs"
LABEL = {
    "sf_seed_1001": "ScenarioFlow 시드 1001",
    "sf_seed_1002": "ScenarioFlow 시드 1002",
    "sf_seed_1003": "ScenarioFlow 시드 1003",
    "sf_released": "ScenarioFlow 공개 체크포인트",
    "filtered_hs": "FHS",
    "historical_sim": "상태 매칭 HS",
    "garch_ccc": "GARCH-CCC",
}
SUBPERIODS = {
    "2018년": ("2018-01-01", "2018-12-31"),
    "2020-02~06": ("2020-02-01", "2020-06-30"),
    "2022년": ("2022-01-01", "2022-12-31"),
}
PERIOD_NAME = {"B10": "테스트 구간 (B10)", "A10": "검증 구간 (A10)"}
REPRO_CRITERIA = {  # 사전 등록 9절
    "sf_seed": (3.15, 3.21),
    "sf_released": ((3.15, 3.21), (0.72, 0.84)),
    "baseline_mean": {"filtered_hs": 3.270, "historical_sim": 3.283, "garch_ccc": 3.341},
}


# ---------------------------------------------------------------- 불러오기


def load_deck(model: str, period: str):
    want = C.PERIODS[period]
    path = C.RUNS / "decks" / model / f"{period}.npz"
    if not path.exists() and period.endswith("10"):
        path = C.RUNS / "decks" / model / f"{period[:-2]}5.npz"
    if not path.exists():
        return None
    z = np.load(path, allow_pickle=False)
    idx = z["window_indices"]
    pos = np.searchsorted(idx, want)
    if pos.max() >= len(idx) or not np.array_equal(idx[pos], want):
        raise ValueError(f"{model}/{path.name} does not contain all {period} windows")
    return {
        "levels": z["levels"][pos],
        "origin": z["origin"][pos],
        "realized": z["realized"][pos],
        "dates": z["origin_dates"][pos],
        "source": path.name,
    }


# ---------------------------------------------------------------- 채점


def score_deck(deck) -> dict:
    out = {}
    for k, h in enumerate(C.HORIZONS):
        sim = C.asset_returns(deck["levels"][:, :, k, :], deck["origin"], h)
        real = C.asset_returns(deck["realized"][:, k, :], deck["origin"], h)
        for p in C.PORTFOLIOS:
            xs = np.sort(C.portfolio_return(p, *sim), axis=-1)
            xr = C.portfolio_return(p, *real)
            out[(p.name, h, "crps")] = C.crps_from_sorted(xs, xr)
            out[(p.name, h, "realized")] = xr
            for a in C.ALPHAS:
                v, e = C.var_es(xs, a)
                v2, e2, fixed = C.enforce_negative(v, e)
                out[(p.name, h, a)] = {
                    "fz0": C.fz0(xr, v2, e2, a),
                    "hit": (xr <= v).astype(np.float64),
                    "fixed": fixed.astype(np.float64),
                    "as": C.acerbi_szekely(xr, v2, e2, a, 2.0),
                    "as_invalid": (~((2.0 * v2 <= e2) & (e2 <= v2) & (v2 <= 0.0))).astype(np.float64),
                    "var": v,
                    "es": e,
                }
    return out


def compare(scores, sf_models, key, metric="fz0", mask=None, base=BASE):
    base_s = scores[base][key][metric]
    diffs = [scores[m][key][metric] - base_s for m in sf_models]
    if mask is not None:
        diffs = [d[mask] for d in diffs]
    d = np.mean(diffs, axis=0)
    lo, hi = C.circular_block_bootstrap_ci(d)
    no_t, no_p, no_n = C.nonoverlap_t(d)
    return {
        "mean_diff": float(d.mean()),
        "ci_lo": lo,
        "ci_hi": hi,
        "nw_t": C.newey_west_t(d),
        "nonoverlap_t": no_t,
        "nonoverlap_p": no_p,
        "nonoverlap_n": no_n,
        "seed_means": [float(x.mean()) for x in diffs],
        "n": int(d.shape[0]),
    }


def rate_ci(series):
    lo, hi = C.circular_block_bootstrap_ci(series)
    return float(np.mean(series)), lo, hi


# ---------------------------------------------------------------- 재현 점검


def read_repro():
    rows = []
    base_dir = C.RUNS / "repro"
    targets = [(f"sf_seed_{s}", base_dir / f"sf_seed_{s}") for s in C.TRAIN_SEEDS]
    targets += [("sf_released", base_dir / "sf_released")]
    targets += [(b, base_dir / "baselines" / b) for b in C.BASELINES]
    for name, folder in targets:
        path = folder / "results_current_panel.json"
        if not path.exists():
            rows.append({"model": name, "crps": np.nan, "cov90": np.nan, "pass": "미완료"})
            continue
        doc = json.loads(path.read_text())
        crps = float(doc["panel_b_crps"]["overall"])
        cov = float(doc["current_panel_iv_metrics"]["cov90"])
        if name.startswith("sf_seed"):
            lo, hi = REPRO_CRITERIA["sf_seed"]
            ok = lo <= crps <= hi
        elif name == "sf_released":
            (lo, hi), (clo, chi) = REPRO_CRITERIA["sf_released"]
            ok = lo <= crps <= hi and clo <= cov <= chi
        else:
            ok = abs(crps - REPRO_CRITERIA["baseline_mean"][name]) <= 0.02
        rows.append({"model": name, "crps": crps, "cov90": cov, "pass": "통과" if ok else "불통과"})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 보고


def fmt(x, nd=4):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--period", default=C.PRIMARY_PERIOD, choices=["A10", "B10"])
    args = parser.parse_args()
    period = args.period

    decks = {m: load_deck(m, period) for m in SF_SEEDS + OTHER_MODELS}
    decks = {m: d for m, d in decks.items() if d is not None}
    if BASE not in decks:
        raise SystemExit("FHS 경로가 없음")
    ref = decks[BASE]
    for m, d in decks.items():
        if not (np.array_equal(d["origin"], ref["origin"]) and np.array_equal(d["realized"], ref["realized"])):
            raise SystemExit(f"{m}: 평가 시점 또는 실현값이 FHS와 다름")
    scores = {m: score_deck(d) for m, d in decks.items()}
    seeds = [m for m in SF_SEEDS if m in decks]
    dates = pd.to_datetime(ref["dates"])
    vix0 = ref["origin"][:, C.F["vix"]]

    out_dir = C.RESULTS / period
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_dir = C.RUNS / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    # 모델별 점수표와 평가 시점별 점수
    rows, wrows = [], []
    for m, sc in scores.items():
        for p in C.PORTFOLIOS:
            for h in C.HORIZONS:
                crps = sc[(p.name, h, "crps")]
                for a in C.ALPHAS:
                    s = sc[(p.name, h, a)]
                    rows.append({
                        "model": m, "portfolio": p.name, "horizon": h, "alpha": a,
                        "mean_fz0": s["fz0"].mean(), "hit_rate": s["hit"].mean(),
                        "fixed_n": int(s["fixed"].sum()), "mean_as": s["as"].mean(),
                        "as_invalid_n": int(s["as_invalid"].sum()), "mean_crps": crps.mean(),
                        "n": len(crps),
                    })
                    if p.name == C.PRIMARY_PORTFOLIO:
                        for i in range(len(crps)):
                            wrows.append({
                                "model": m, "portfolio": p.name, "horizon": h, "alpha": a,
                                "origin_date": ref["dates"][i], "realized": sc[(p.name, h, "realized")][i],
                                "var": s["var"][i], "es": s["es"][i], "fz0": s["fz0"][i], "hit": s["hit"][i],
                            })
    model_df = pd.DataFrame(rows)
    model_df.to_csv(out_dir / "model_scores.csv", index=False)
    pd.DataFrame(wrows).to_csv(eval_dir / f"{period}_window_scores_primary_portfolio.csv", index=False)

    # 비교 (FHS 대비). ScenarioFlow는 재학습 시드 평균, 나머지는 단일 모델
    groups = {}
    if seeds:
        groups["ScenarioFlow(재학습 시드 평균)"] = seeds
    for m in ("sf_released", "historical_sim", "garch_ccc"):
        if m in decks:
            groups[LABEL[m]] = [m]
    comp_rows = []
    for gname, members in groups.items():
        for p in C.PORTFOLIOS:
            for h in C.HORIZONS:
                for a in C.ALPHAS:
                    r = compare(scores, members, (p.name, h, a))
                    comp_rows.append({"group": gname, "portfolio": p.name, "horizon": h, "alpha": a,
                                      "subset": "전체", **r})
        for sname, (start, end) in list(SUBPERIODS.items()) + [("평가 시점 VIX ≥ 25", (None, None))]:
            mask = (vix0 >= 25.0) if start is None else np.asarray((dates >= start) & (dates <= end))
            if mask.sum() < 4:
                continue
            r = compare(scores, members, (C.PRIMARY_PORTFOLIO, C.PRIMARY_HORIZON, C.PRIMARY_ALPHA), mask=mask)
            comp_rows.append({"group": gname, "portfolio": C.PRIMARY_PORTFOLIO, "horizon": C.PRIMARY_HORIZON,
                              "alpha": C.PRIMARY_ALPHA, "subset": sname, **r})
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(out_dir / "comparisons.csv", index=False)

    # 주 판정
    key = (C.PRIMARY_PORTFOLIO, C.PRIMARY_HORIZON, C.PRIMARY_ALPHA)
    lines = [f"# 1차 실험(미국) 결과: {PERIOD_NAME[period]}", ""]
    if period == "B10":
        lines.append("예측 대상 기간 2017-12-08 ~ 2023-02-23, 10거래일 간격 평가 시점 129개.")
    else:
        lines.append("2016~2017 평온기, 평가 시점 45개. 판정에 쓰지 않음.")
    lines += ["", "## 재현 점검 (검증 구간, 원 논문 설정)", "", "| 모델 | CRPS | 90% 포함률 | 기준 |", "|---|---|---|---|"]
    for _, r in read_repro().iterrows():
        lines.append(f"| {LABEL.get(r.model, r.model)} | {fmt(r.crps)} | {fmt(r.cov90, 3)} | {r['pass']} |")

    lines += ["", "## 주 지표: 연금형(P1, 환헤지 0%), 보유기간 30거래일, 5% VaR·ES의 FZ0 점수 (낮을수록 좋음)", ""]
    lines += ["| 모델 | FZ0 평균 | 5% VaR 초과율 |", "|---|---|---|"]
    for m in scores:
        s = scores[m][key]
        lines.append(f"| {LABEL[m]} | {fmt(s['fz0'].mean())} | {fmt(s['hit'].mean(), 3)} |")
    if seeds:
        r = compare(scores, seeds, key)
        if len(seeds) == len(SF_SEEDS) and period == "B10":
            verdict = C.decide((r["ci_lo"], r["ci_hi"]), r["seed_means"])
        elif period == "B10":
            verdict = f"판정 보류 (재학습 시드 {len(seeds)}/3, 중간 결과)"
        else:
            verdict = "검증 구간이라 판정하지 않음"
        lines += [
            "",
            f"ScenarioFlow(재학습 시드 {len(seeds)}개 평균) − FHS: 평균 {fmt(r['mean_diff'])}, "
            f"95% 신뢰구간 [{fmt(r['ci_lo'])}, {fmt(r['ci_hi'])}]",
            f"- 시드별 평균 차이: " + ", ".join(f"{s}: {fmt(v)}" for s, v in zip(seeds, r["seed_means"])),
            f"- 확인용: Newey–West t = {fmt(r['nw_t'], 2)}, 비겹침 표본 t = {fmt(r['nonoverlap_t'], 2)} "
            f"(p = {fmt(r['nonoverlap_p'], 3)}, n = {r['nonoverlap_n']})",
            f"- **판정: {verdict}**",
        ]
        hits = np.mean([scores[m][key]["hit"] for m in seeds], axis=0)
        rate, lo, hi = rate_ci(hits)
        trigger = (lo > C.PRIMARY_ALPHA or hi < C.PRIMARY_ALPHA)
        lines += [
            f"- ScenarioFlow 5% VaR 초과율 {fmt(rate, 3)}, 95% 신뢰구간 [{fmt(lo, 3)}, {fmt(hi, 3)}]"
            + (" → 5%를 벗어남" if trigger else " → 5% 포함"),
        ]
        if period == "B10" and len(seeds) == len(SF_SEEDS):
            go = verdict != "ScenarioFlow 우위" or trigger
            lines.append(f"- 2단계(보정·꼬리 학습) 진행: {'예' if go else '아니오'}")

    lines += ["", "## 보조: 하위 구간 (평가 시점 기준, 주 지표의 FHS 대비 차이)", "",
              "| 비교 | 하위 구간 | 시점 수 | 평균 차이 | 95% 신뢰구간 |", "|---|---|---|---|---|"]
    sub = comp_df[comp_df.subset != "전체"]
    for _, r in sub.iterrows():
        lines.append(f"| {r.group} − FHS | {r.subset} | {r.n} | {fmt(r.mean_diff)} | [{fmt(r.ci_lo)}, {fmt(r.ci_hi)}] |")

    lines += ["", "## 보조: 포트폴리오·보유기간·α별 FHS 대비 FZ0 차이 (ScenarioFlow 시드 평균)", "",
              "| 포트폴리오 | 보유기간 | α | 평균 차이 | 95% 신뢰구간 |", "|---|---|---|---|---|"]
    if seeds:
        grid = comp_df[(comp_df.group == "ScenarioFlow(재학습 시드 평균)") & (comp_df.subset == "전체")]
        for _, r in grid.iterrows():
            lines.append(f"| {r.portfolio} | {r.horizon} | {r.alpha} | {fmt(r.mean_diff)} | [{fmt(r.ci_lo)}, {fmt(r.ci_hi)}] |")

    lines += ["", "## 보조: 모델별 VaR 초과율 (P1 환헤지 0%, 30거래일)", "", "| 모델 | 5% | 2.5% | 1% |", "|---|---|---|---|"]
    for m in scores:
        rates = [scores[m][(C.PRIMARY_PORTFOLIO, 30, a)]["hit"].mean() for a in C.ALPHAS]
        lines.append(f"| {LABEL[m]} | " + " | ".join(fmt(x, 3) for x in rates) + " |")
    fixed_total = int(model_df.fixed_n.sum())
    lines += ["", f"FZ0 정의역 밖이라 옮긴 예측 수(전체 표): {fixed_total}", ""]
    lines.append("모델별 시나리오 파일: " + ", ".join(f"{m}={d['source']}" for m, d in decks.items()))
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
