"""한국 패널 구축 (2차 실험). data/raw/ 원자료 → data/kr/scenarioflow/

원 저장소 data/ 와 같은 파일 형식. 학습·추론에 --data_dir 로 이 폴더를 주면 원본 코드가 그대로 읽음.
변수 구성은 docs/data.md 3절. 바꾸면 문서도 같이 고친다.

- 내재변동성: KOSPI200 옵션 평균 내재변동성 전체·콜·풋(KRX [15011]), 소수 단위. 1×3 곡면 → iv_count=3
- 요인 13개: 로그 수준 8개는 `_logret`, 차분 5개는 `_diff` 짝 열. 원본 state.py가 짝 열 이름으로 변환 결정
- 달력: KOSPI200 종가가 있는 날. 시작 = 16개 변수가 모두 있는 첫날(VKOSPI 2003-01-02), 끝 2026-12-16
- 국내(KRX·ECOS): 날짜 t 이하 마지막 관측. 해외(FRED·MSCI): t 미만 마지막 관측(미국 종가가 한국 장 마감 뒤 → 1영업일 시차)
- 빈 날은 앞 값으로만 채움. 채움 칸 = 국내는 t에 관측 없음, 해외는 t 직전 평일에 관측 없음
- 내재변동성이 100%를 넘는 날이 있어 원본 기본 상한(--iv_upper_bound 1.0)이면 잘림. 학습 때 상한 지정 필요

사용 (프로젝트 루트에서):
  third_party/ScenarioFlow/.venv/bin/python -I experiments/kr/build_panel.py
출력 (data/kr/scenarioflow/):
  원본과 같은 이름의 파일 5개, aux_rates.csv(CD 91일·미국 3개월 금리, 모델 입력 아님), build_report.json
"""

from __future__ import annotations

import json
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "kr" / "scenarioflow"
UPSTREAM = ROOT / "third_party" / "ScenarioFlow"
COMBINED = RAW / "combined" / "지수_변동성_MSCI_한시트_20000103_20261216.xlsx"
END = pd.Timestamp("2026-12-16")
IV_UPPER_BOUND = 1.0  # 원본 기본 상한. 넘는 날은 보고만 함

# 이름 → (출처, 해외 여부)
SOURCE = {
    "iv_all": ("KRX 15011 전체", False),
    "iv_call": ("KRX 15011 콜", False),
    "iv_put": ("KRX 15011 풋", False),
    "kospi200": ("KRX 11003", False),
    "kosdaq": ("KRX 11003", False),
    "vkospi": ("KRX 11012", False),
    "usdkrw": ("ECOS 731Y003 15:30", False),
    "msci_acwi": ("MSCI USD 가격", True),
    "dxy": ("FRED DEX* 6개", True),
    "wti": ("FRED DCOILWTICO", True),
    "jpyusd": ("FRED DEXJPUS", True),
    "ktb3y": ("ECOS 817Y002", False),
    "ktb10y": ("ECOS 817Y002", False),
    "us10y": ("FRED DGS10", True),
    "aa_spread": ("ECOS AA- − 국고3년", False),
    "bbb_spread": ("ECOS BBB- − 국고3년", False),
    "cd91": ("ECOS 817Y002", False),
    "ust_3m": ("FRED DTB3", True),
}
IV_NAMES = ("iv_all", "iv_call", "iv_put")  # 이 순서가 iv:00~02
LOG_LEVEL = ("kospi200", "kosdaq", "vkospi", "usdkrw", "msci_acwi", "dxy", "wti", "jpyusd")
DIFF_LEVEL = ("ktb3y", "ktb10y", "us10y", "aa_spread", "bbb_spread")  # 단위 %
FACTORS = LOG_LEVEL + DIFF_LEVEL  # 순서 = 패널 요인 열 순서
AUX = ("cd91", "ust_3m")

# ICE 달러지수 산식: 50.14348112 × EURUSD^-0.576 × USDJPY^0.136 × GBPUSD^-0.119
#                  × USDCAD^0.091 × USDSEK^0.042 × USDCHF^0.036
DXY_CONST = 50.14348112
DXY_WEIGHTS = {
    "DEXUSEU": -0.576,  # 유로당 달러
    "DEXJPUS": 0.136,  # 달러당 엔
    "DEXUSUK": -0.119,  # 파운드당 달러
    "DEXCAUS": 0.091,  # 달러당 캐나다달러
    "DEXSDUS": 0.042,  # 달러당 크로나
    "DEXSZUS": 0.036,  # 달러당 프랑
}

# ---------------------------------------------------------------- 원자료 읽기

_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def read_xlsx(path: Path) -> pd.DataFrame:
    """시트 1개 xlsx를 표준 라이브러리로 읽음(원본 환경에 openpyxl 없음). 첫 열은 날짜(엑셀 일련번호).

    빈 칸은 NaN. 두 원자료 엑셀에서 pd.read_excel과 값이 같음을 확인함.
    """
    with zipfile.ZipFile(path) as z:
        sheets = [n for n in z.namelist() if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", n)]
        if len(sheets) != 1:
            raise ValueError(f"{path.name}: 시트 {len(sheets)}개")
        shared = ET.fromstring(z.read("xl/sharedStrings.xml"))
        sheet = ET.fromstring(z.read(sheets[0]))
    strings = ["".join(t.text or "" for t in si.iter(_NS + "t")) for si in shared.iter(_NS + "si")]
    rows = []
    for row in sheet.iter(_NS + "row"):
        cells = {}
        for c in row.iter(_NS + "c"):
            v = c.find(_NS + "v")
            if v is None:
                continue
            col = 0
            for ch in re.match(r"[A-Z]+", c.get("r")).group():
                col = col * 26 + ord(ch) - 64
            cells[col - 1] = strings[int(v.text)] if c.get("t") == "s" else float(v.text)
        rows.append(cells)
    header, body = rows[0], rows[1:]
    data = np.full((len(body), max(header) + 1), np.nan)
    for i, cells in enumerate(body):
        for j, value in cells.items():
            data[i, j] = value
    dates = pd.to_datetime(data[:, 0], unit="D", origin="1899-12-30")
    return pd.DataFrame(data[:, 1:], index=dates, columns=[header[j] for j in range(1, data.shape[1])])


def pick(df: pd.DataFrame, key: str) -> pd.Series:
    """열 이름에 key가 든 열 하나, 빈 칸 뺌."""
    matches = [c for c in df.columns if key in c]
    if len(matches) != 1:
        raise KeyError(f"열 이름에 '{key}'가 든 열이 {len(matches)}개")
    return df[matches[0]].dropna()


def _one(folder: Path, pattern: str) -> Path:
    paths = sorted(folder.glob(pattern))
    if len(paths) != 1:
        raise FileNotFoundError(f"{folder / pattern}: {len(paths)}개")
    return paths[0]


def _clean(values, dates, label: str) -> pd.Series:
    s = pd.Series(pd.to_numeric(values, errors="coerce").to_numpy(), index=dates).dropna().sort_index()
    if s.index.has_duplicates:
        raise ValueError(f"{label}: 날짜 중복")
    return s


def ecos(name: str) -> pd.Series:
    path = _one(RAW / "ecos", f"ecos_*_{name}.csv")
    df = pd.read_csv(path, dtype={"TIME": str})
    return _clean(df["DATA_VALUE"], pd.to_datetime(df["TIME"], format="%Y%m%d"), path.name)


def fred(series_id: str) -> pd.Series:
    path = _one(RAW / "fred", f"fred_{series_id}_*.csv")
    df = pd.read_csv(path)
    return _clean(df[series_id], pd.to_datetime(df["observation_date"]), path.name)


def dxy() -> pd.Series:
    """ICE 산식으로 달러지수 재계산. 6개 통화가 모두 있는 날만(미국 날짜)."""
    parts = pd.concat({sid: fred(sid) for sid in DXY_WEIGHTS}, axis=1, join="inner")
    log_level = np.log(DXY_CONST) + sum(w * np.log(parts[sid]) for sid, w in DXY_WEIGHTS.items())
    return np.exp(log_level)


def raw_series() -> dict[str, pd.Series]:
    """변수별 원자료 관측(제공처 날짜 그대로). 내재변동성 소수, 금리·스프레드 %."""
    comb = read_xlsx(COMBINED)
    ktb3 = ecos("ktb_3y")
    return {
        "iv_all": pick(comb, "내재변동성 전체") / 100.0,
        "iv_call": pick(comb, "내재변동성 콜") / 100.0,
        "iv_put": pick(comb, "내재변동성 풋") / 100.0,
        "kospi200": pick(comb, "KOSPI200 종가"),
        "kosdaq": pick(comb, "KOSDAQ 종가"),
        "vkospi": pick(comb, "VKOSPI"),
        "usdkrw": ecos("usdkrw_close1530"),
        "msci_acwi": pick(comb, "MSCI ACWI"),
        "dxy": dxy(),
        "wti": fred("DCOILWTICO"),
        "jpyusd": fred("DEXJPUS"),
        "ktb3y": ktb3,
        "ktb10y": ecos("ktb_10y"),
        "us10y": fred("DGS10"),
        "aa_spread": (ecos("corp_aa-_3y") - ktb3).dropna(),  # 같은 날 값끼리
        "bbb_spread": (ecos("corp_bbb-_3y") - ktb3).dropna(),
        "cd91": ecos("cd_91d"),
        "ust_3m": fred("DTB3"),
    }


# ---------------------------------------------------------------- 날짜 맞춤


def align(obs: pd.Series, cal: pd.DatetimeIndex, foreign: bool) -> dict[str, np.ndarray]:
    """달력 날짜마다 쓸 관측. 국내 t 이하, 해외 t 미만 마지막 관측(앞 값으로만 채움). 없으면 NaN."""
    days = cal.values.astype("datetime64[D]")
    obs_days = obs.index.values.astype("datetime64[D]")
    pos = np.searchsorted(obs_days, days, side="left" if foreign else "right") - 1
    ok = pos >= 0
    pos = np.where(ok, pos, 0)
    expected = np.busday_offset(days, -1, roll="forward") if foreign else days  # 해외 정상 = 직전 평일 관측
    return {
        "value": np.where(ok, obs.to_numpy(dtype=np.float64)[pos], np.nan),
        "source": np.where(ok, obs_days[pos], np.datetime64("NaT", "D")),
        "filled": ok & (obs_days[pos] != expected),
    }


def longest_run(flags: np.ndarray) -> int:
    best = run = 0
    for flag in flags:
        run = run + 1 if flag else 0
        best = max(best, run)
    return best


# ---------------------------------------------------------------- 저장


def write_files(cal: pd.DatetimeIndex, iv: pd.DataFrame, levels: pd.DataFrame,
                returns: pd.DataFrame, aux: pd.DataFrame) -> None:
    """원본 data/ 와 같은 키·열 이름. 로더가 쓰는 건 npz `surface`, parquet `date`, 요인 parquet 2개뿐.

    - vol npz: surface(날짜 × 1 × 3), ret(KOSPI200 로그수익률, 첫날 0), price(KOSPI200).
      원본의 slopes·skews·levels는 곡면 적합 요약값이라 1×3 평균 내재변동성에선 정의 안 됨 → 뺌
    - 곡면 parquet: date + 3칸 + price·return. 원본의 적합 진단 열(r_squared 등)은 해당 없음 → 뺌
    """
    OUT.mkdir(parents=True, exist_ok=True)
    price = levels["kospi200"].to_numpy()
    ret = np.concatenate([[0.0], np.diff(np.log(price))])
    np.savez(OUT / "vol_surface_with_ret.npz", surface=iv.to_numpy()[:, None, :], ret=ret, price=price)
    frame = pd.DataFrame({"date": cal.as_unit("ns")})
    for name in IV_NAMES:
        frame[name] = iv[name].to_numpy()
    frame["price"] = price
    frame["return"] = ret
    frame.to_parquet(OUT / "spx_vol_surface_history_full_data_fixed.parquet", index=False)
    levels.set_axis(cal.as_unit("ms")).to_parquet(OUT / "multi_factor_levels.parquet")
    returns.set_axis(cal.as_unit("ms")).to_parquet(OUT / "multi_factor_returns.parquet")
    np.savez(
        OUT / "multi_factor_data.npz",
        dates=cal.values.astype("datetime64[D]"),
        levels=levels.to_numpy(dtype=np.float32),
        level_columns=np.array(list(levels.columns), dtype=str),  # object 배열이면 allow_pickle=False로 못 읽음
        returns=returns.to_numpy(dtype=np.float32),
        return_columns=np.array(list(returns.columns), dtype=str),
    )
    aux.rename_axis("date").to_csv(OUT / "aux_rates.csv", date_format="%Y-%m-%d")


# ---------------------------------------------------------------- 점검


def upstream_check(cal: pd.DatetimeIndex, iv: pd.DataFrame, levels: pd.DataFrame,
                   returns: pd.DataFrame) -> tuple[dict[str, str], dict]:
    """원본 로더로 다시 읽어 값이 같은지 확인하고, 원본 규칙으로 변수별 변환을 받음."""
    if str(UPSTREAM / "src") not in sys.path:
        sys.path.insert(0, str(UPSTREAM / "src"))
    from scenarioflow.data import load_aligned_iv_factor_panel
    from scenarioflow.state import build_unified_variable_specs, clean_nonpositive_log_level_factors

    panel, columns, dates = load_aligned_iv_factor_panel(data_dir=OUT)
    expected_columns = ([f"iv:{i:02d}" for i in range(len(IV_NAMES))]
                        + [f"factor:{c}" for c in [*levels.columns, *returns.columns]])
    expected = np.concatenate(
        [iv.to_numpy(), levels.to_numpy(), returns.ffill().fillna(0.0).to_numpy()], axis=1
    ).astype(np.float32)  # 로더가 수익률 열 빈칸을 앞 값·0으로 채우는 것까지 재현
    if columns != expected_columns:
        raise AssertionError(f"열 이름 불일치: {columns}")
    if not np.array_equal(dates.values.astype("datetime64[D]"), cal.values.astype("datetime64[D]")):
        raise AssertionError("날짜 불일치")
    if not np.array_equal(panel, expected):
        raise AssertionError("원본 로더로 읽은 값이 만든 값과 다름")
    cleaned, report = clean_nonpositive_log_level_factors(
        panel, columns, iv_count=len(IV_NAMES), positive_level_policy="reference_based"
    )
    specs = build_unified_variable_specs(
        columns, panel=cleaned, iv_count=len(IV_NAMES),
        positive_level_policy="reference_based", iv_transform="bounded_logit",
    )
    names = list(IV_NAMES) + list(FACTORS)
    return {name: spec.transform for name, spec in zip(names, specs)}, report


def dxy_check(index: pd.Series) -> dict:
    """재계산 DXY 점검: 연준 광의 달러지수(DTWEXBGS) 상관, 원 저장소 dxy(ICE DX-Y.NYB)와 차이. 미국 날짜 기준."""
    out = {}
    both = pd.concat([index, fred("DTWEXBGS")], axis=1, join="inner")
    out["vs_DTWEXBGS"] = {
        "n": len(both),
        "level_corr": float(both.corr().iloc[0, 1]),
        "logret_corr": float(np.log(both).diff().dropna().corr().iloc[0, 1]),
    }
    ours = index.rename("ours")
    ours.index = ours.index.as_unit("ns")
    ice = pd.read_parquet(UPSTREAM / "data" / "multi_factor_levels.parquet")["dxy"].astype(np.float64)
    ice.index = ice.index.as_unit("ns")
    both = pd.concat([ours, ice.rename("ice")], axis=1, join="inner").dropna()
    gap = (both["ours"] / both["ice"] - 1.0).abs() * 100.0
    out["vs_upstream_ice_dxy"] = {
        "n": len(both),
        "mean_abs_pct_diff": float(gap.mean()),
        "max_abs_pct_diff": float(gap.max()),
        "logret_corr": float(np.log(both).diff().dropna().corr().iloc[0, 1]),
    }
    return out


# ---------------------------------------------------------------- 실행


def main() -> None:
    raw = raw_series()
    cal = raw["kospi200"].index
    cal = cal[cal <= END]
    names = IV_NAMES + FACTORS + AUX
    aligned = {n: align(raw[n], cal, SOURCE[n][1]) for n in names}
    ready = np.all([~np.isnan(aligned[n]["value"]) for n in IV_NAMES + FACTORS], axis=0)
    start = int(np.argmax(ready))  # 모델 변수 16개가 모두 있는 첫날
    cal = cal[start:]
    aligned = {n: {k: v[start:] for k, v in a.items()} for n, a in aligned.items()}
    if any(np.isnan(aligned[n]["value"]).any() for n in names):
        raise ValueError("시작일 뒤에 빈 값")

    def table_of(keys) -> pd.DataFrame:
        return pd.DataFrame({n: aligned[n]["value"] for n in keys}, index=cal)

    iv, levels, aux = table_of(IV_NAMES), table_of(FACTORS), table_of(AUX)
    with np.errstate(invalid="ignore"):  # 음수 WTI의 로그수익률은 NaN(원본 crude_oil_logret과 같음)
        returns = pd.concat(
            [np.log(levels[list(LOG_LEVEL)]).diff().add_suffix("_logret"),
             levels[list(DIFF_LEVEL)].diff().add_suffix("_diff")],
            axis=1,
        )
    write_files(cal, iv, levels, returns, aux)
    transforms, cleaning = upstream_check(cal, iv, levels, returns)

    rows = []
    for n in names:
        a = aligned[n]
        rows.append({
            "name": n,
            "source": SOURCE[n][0] + (" (t-1)" if SOURCE[n][1] else ""),
            "transform": transforms.get(n, "보조"),
            "first_obs": str(a["source"][0]),
            "last_obs": str(a["source"][-1]),
            "n_obs": int((~a["filled"]).sum()),
            "filled": int(a["filled"].sum()),
            "longest_gap": longest_run(a["filled"]),
            "min": float(a["value"].min()),
            "max": float(a["value"].max()),
        })
    over = {n: [str(d.date()) for d in iv.index[iv[n] >= IV_UPPER_BOUND]] for n in IV_NAMES}
    report = {
        "start": str(cal[0].date()),
        "end": str(cal[-1].date()),
        "n_days": len(cal),
        "iv_count": len(IV_NAMES),
        "series": rows,
        "upstream_cleaning_report": cleaning,
        f"iv_at_or_above_{IV_UPPER_BOUND}": over,
        "dxy_check": dxy_check(raw["dxy"]),
    }
    (OUT / "build_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    table = pd.DataFrame(rows)
    print(f"한국 패널: {report['start']} ~ {report['end']}, {len(cal)}거래일, 곡면 1×{len(IV_NAMES)} + 요인 {len(FACTORS)}개 → {OUT}")
    print("first_obs/last_obs = 첫날·마지막 날에 쓴 관측일, n_obs = 그날 새 관측, filled = 앞 값으로 채운 칸, longest_gap = 연속 채움 최대")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.5g}"))
    print(f"원본 규칙(reference_based): 음수가 있어 로그 대신 차분으로 바뀐 요인 {cleaning['diff_fallback_columns']}")
    print(f"내재변동성 ≥ {IV_UPPER_BOUND} (원본 기본 상한, 이 값 이상은 logit에서 잘림): {over}")
    for key, value in report["dxy_check"].items():
        print(f"DXY 점검 {key}: " + ", ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in value.items()))


if __name__ == "__main__":
    main()
