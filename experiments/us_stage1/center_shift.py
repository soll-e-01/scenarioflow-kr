"""중심 보정 (탐색적, 사전 등록 밖). 사전 등록 변경 기록 2026-12-17 08:40 항목에 방법을 먼저 적고 실행.

시나리오 수익률 전체를 평가 시점마다 b만큼 평행 이동: x → x + b. VaR·ES도 b만큼 이동.
b는 예측 기간이 끝난 평가 시점들의 (실제 수익률 − 시나리오 중앙값) 평균.

- 고정형: 검증 구간(A10) 45개 시점 평균
- 갱신형: 테스트 구간(B10)의 평가 시점 i마다 A10 전체 + 예측 기간이 끝난 B10 시점(j ≤ i − 3) 평균
- b는 모델·포트폴리오·보유기간마다 따로 계산. ScenarioFlow 재학습 시드 3개와 FHS에 같은 방식 적용
- 판정은 사전 등록 7절과 같은 규칙(ScenarioFlow 시드 평균 − 같은 방식으로 보정한 FHS)

사용 (프로젝트 루트에서):
  third_party/ScenarioFlow/.venv/bin/python experiments/us_stage1/center_shift.py
출력: results/us_stage1/center/summary.md 와 표(csv)
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

import common as C
import evaluate as E
from calibrate import GAP, METHODS, compare, fmt, tail_inputs


def shifted_scores(v, e, xr, alpha, b):
    v2, e2, _ = C.enforce_negative(v + b, e + b)
    return C.fz0(xr, v2, e2, alpha), (xr <= v + b).astype(np.float64)


def updating_shift(resid_a, resid_b):
    """시점 i마다 A10 전체 + B10의 0..i−GAP 시점 잔차 평균."""
    sum_a, n_a = resid_a.sum(), resid_a.shape[0]
    cum_b = np.cumsum(resid_b)
    out = np.empty(resid_b.shape[0])
    for i in range(resid_b.shape[0]):
        j = i - GAP
        total = sum_a + (cum_b[j] if j >= 0 else 0.0)
        out[i] = total / (n_a + max(j + 1, 0))
    return out


def center_model(deck_a, deck_b):
    res = {}
    for k, h in enumerate(C.HORIZONS):
        for p in C.PORTFOLIOS:
            _, _, ma, xa = tail_inputs(deck_a, p, k, h, C.PRIMARY_ALPHA)
            _, _, mb, xb = tail_inputs(deck_b, p, k, h, C.PRIMARY_ALPHA)
            ra, rb = xa - ma, xb - mb
            b_fixed = float(ra.mean())
            b_upd = updating_shift(ra, rb)
            for a in C.ALPHAS:
                vb, eb, _, _ = tail_inputs(deck_b, p, k, h, a)
                out = {}
                for method, b in (("보정 전", 0.0), ("고정형", b_fixed), ("갱신형", b_upd)):
                    fz, hit = shifted_scores(vb, eb, xb, a, b)
                    out[method] = {"fz0": fz, "hit": hit}
                res[(p.name, h, a)] = {"scores": out, "b_fixed": b_fixed, "b_updating": b_upd}
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="*", default=E.SF_SEEDS + [E.BASE])
    args = parser.parse_args()

    decks = {}
    for m in args.models:
        a, b = E.load_deck(m, "A10"), E.load_deck(m, "B10")
        if a is None or b is None:
            raise SystemExit(f"{m}: A10 또는 B10 시나리오가 없음")
        decks[m] = (a, b)
    ref_b = decks[E.BASE][1]
    for m, (_, b) in decks.items():
        if not np.array_equal(b["realized"], ref_b["realized"]):
            raise SystemExit(f"{m}: B10 실현값이 FHS와 다름")

    res = {m: center_model(a, b) for m, (a, b) in decks.items()}
    seeds = [m for m in E.SF_SEEDS if m in res]
    key = (C.PRIMARY_PORTFOLIO, C.PRIMARY_HORIZON, C.PRIMARY_ALPHA)
    out_dir = C.RESULTS / "center"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for m, r in res.items():
        for (pname, h, a), item in r.items():
            for method in METHODS:
                s = item["scores"][method]
                b = 0.0 if method == "보정 전" else item["b_fixed"] if method == "고정형" else float(np.median(item["b_updating"]))
                rows.append({"model": m, "method": method, "portfolio": pname, "horizon": h, "alpha": a,
                             "shift": b, "mean_fz0": float(s["fz0"].mean()), "hit_rate": float(s["hit"].mean())})
    pd.DataFrame(rows).to_csv(out_dir / "model_scores.csv", index=False)

    comp_rows = []
    for (pname, h, a) in res[E.BASE]:
        for method in METHODS:
            r = compare(res, seeds, (pname, h, a), method)
            comp_rows.append({"portfolio": pname, "horizon": h, "alpha": a, "method": method,
                              **{k: v for k, v in r.items() if k != "seed_means"},
                              "seed_means": ";".join(f"{x:.4f}" for x in r["seed_means"])})
    pd.DataFrame(comp_rows).to_csv(out_dir / "comparisons.csv", index=False)

    lines = ["# 중심 보정 결과 (탐색적, 사전 등록 밖)", "",
             "시나리오 수익률 전체를 평가 시점마다 b만큼 평행 이동. b는 예측 기간이 끝난 평가 시점의 "
             "(실제 수익률 − 시나리오 중앙값) 평균. 고정형은 검증 구간, 갱신형은 검증 구간 + 끝난 테스트 구간 시점. "
             "평가는 테스트 구간 129개 시점.", "",
             "## 주 지표: 연금형(P1, 환헤지 0%), 보유기간 30거래일, 5%", "",
             "| 모델 | 고정형 b | 갱신형 b (처음 → 끝, 범위) | FZ0 보정 전 | 고정형 | 갱신형 | 초과율 보정 전 | 고정형 | 갱신형 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for m, r in res.items():
        item = r[key]
        bu = item["b_updating"] * 100
        sc = item["scores"]
        lines.append(
            f"| {E.LABEL[m]} | {item['b_fixed'] * 100:+.2f}%p | {bu[0]:+.2f} → {bu[-1]:+.2f}%p ({bu.min():+.2f} ~ {bu.max():+.2f}) | "
            + " | ".join(fmt(float(sc[x]["fz0"].mean())) for x in METHODS) + " | "
            + " | ".join(fmt(float(sc[x]["hit"].mean()), 3) for x in METHODS) + " |"
        )
    lines += ["", f"## 판정 (ScenarioFlow 재학습 시드 {len(seeds)}개 평균 − FHS, 같은 방식으로 보정)", "",
              "| 방법 | 평균 차이 | 95% 신뢰구간 | 시드별 평균 차이 | Newey–West t | 비겹침 t (p) | 판정 |",
              "|---|---|---|---|---|---|---|"]
    for method in METHODS:
        r = compare(res, seeds, key, method)
        lines.append(f"| {method} | {fmt(r['mean_diff'])} | [{fmt(r['ci_lo'])}, {fmt(r['ci_hi'])}] | "
                     + ", ".join(fmt(x) for x in r["seed_means"])
                     + f" | {fmt(r['nw_t'], 2)} | {fmt(r['nonoverlap_t'], 2)} ({fmt(r['nonoverlap_p'], 3)}) | {r['verdict']} |")
    for method in ("고정형", "갱신형"):
        hits = np.mean([res[m][key]["scores"][method]["hit"] for m in seeds], axis=0)
        lo, hi = C.circular_block_bootstrap_ci(hits)
        lines.append(f"- {method} 보정 뒤 ScenarioFlow 5% VaR 초과율 {fmt(float(hits.mean()), 3)}, "
                     f"95% 신뢰구간 [{fmt(lo, 3)}, {fmt(hi, 3)}]")
    comp = pd.DataFrame(comp_rows)
    for method in METHODS:
        s = comp[comp.method == method]
        lines.append(f"- {method}: 117개 조합 중 신뢰구간이 0보다 작은(ScenarioFlow 쪽) 조합 {(s.ci_hi < 0).sum()}개, "
                     f"0보다 큰(FHS 쪽) 조합 {(s.ci_lo > 0).sum()}개")
    lines += ["", "표 전체: `model_scores.csv`(모델·방법별), `comparisons.csv`(포트폴리오·보유기간·α·방법별 판정)."]
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
