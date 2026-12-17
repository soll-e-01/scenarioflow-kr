"""꼬리 학습 λ 선택: 시드 1001 후보 두 개 중 구간 A10 주 지표(P1 헤지 0%, 30거래일, 5%) FZ0 평균이 낮은 쪽.

변경 기록 2026-12-17 10:00. 구간 B는 보지 않음.
출력: results/us_stage1/tail/selection.json, 표준 출력에는 고른 tag(1 또는 2)만.
"""

from __future__ import annotations

import json

import numpy as np

import common as C
from evaluate import load_deck, score_deck

CANDIDATES = {"1": 0.005, "2": 0.02}
KEY = (C.PRIMARY_PORTFOLIO, 30, 0.05)
REFERENCE = ["sf_seed_1001", "filtered_hs"]


def main() -> None:
    rows = {}
    for model in REFERENCE + [f"sf_tail{t}_seed_1001" for t in CANDIDATES]:
        deck = load_deck(model, "A10")
        if deck is None:
            if model.startswith("sf_tail"):
                raise SystemExit(f"구간 A10 경로 없음: {model}")
            continue
        s = score_deck(deck)[KEY]
        rows[model] = {
            "fz0_mean": float(np.mean(s["fz0"])),
            "hit_rate": float(np.mean(s["hit"])),
            "var_median": float(np.median(s["var"])),
        }
    best = min(CANDIDATES, key=lambda t: rows[f"sf_tail{t}_seed_1001"]["fz0_mean"])
    out = C.ROOT / "results" / "us_stage1" / "tail"
    out.mkdir(parents=True, exist_ok=True)
    (out / "selection.json").write_text(
        json.dumps(
            {
                "period": "A10",
                "metric": "P1_h0, 30거래일, α = 5%, FZ0 평균 (낮을수록 좋음)",
                "candidates": CANDIDATES,
                "scores": rows,
                "selected_tag": best,
                "selected_weight": CANDIDATES[best],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(best)


if __name__ == "__main__":
    main()
