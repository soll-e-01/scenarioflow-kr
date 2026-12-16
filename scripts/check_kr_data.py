"""한국 원자료 교차 점검. data/raw/ 의 파일을 읽어 docs/data.md 4절의 숫자를 다시 계산한다.

실행: uv run --no-project --with pandas --with openpyxl python -I scripts/check_kr_data.py
원자료(data/)는 git에 없으므로 같은 파일을 받아 둔 컴퓨터에서만 돈다.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
COMBINED = RAW / "combined" / "지수_변동성_MSCI_한시트_20000103_20261216.xlsx"
KRX_SHEET = RAW / "krx" / "krx_한시트_20000104_20261216.xlsx"


def read_sheet(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path)
    return df.set_index(pd.to_datetime(df.iloc[:, 0])).iloc[:, 1:]


def column(df: pd.DataFrame, key: str) -> pd.Series:
    matches = [c for c in df.columns if key in c]
    if len(matches) != 1:
        raise KeyError(f"열 이름에 '{key}'가 든 열이 {len(matches)}개")
    return pd.to_numeric(df[matches[0]], errors="coerce").dropna().rename(key)


def ecos(name: str) -> pd.Series:
    path = next((RAW / "ecos").glob(f"ecos_*_{name}.csv"))
    df = pd.read_csv(path, dtype={"TIME": str})
    values = pd.to_numeric(df["DATA_VALUE"], errors="coerce").to_numpy()
    return pd.Series(values, index=pd.to_datetime(df["TIME"], format="%Y%m%d"), name=name).dropna().sort_index()


def fred(series_id: str) -> pd.Series:
    path = next((RAW / "fred").glob(f"fred_{series_id}_*.csv"))
    df = pd.read_csv(path)
    values = pd.to_numeric(df[series_id], errors="coerce").to_numpy()
    return pd.Series(values, index=pd.to_datetime(df["observation_date"]), name=series_id).dropna().sort_index()


def joined(*series: pd.Series) -> pd.DataFrame:
    """같은 날짜만 남긴다. 수익률은 이 날짜 축에서 계산해야 기간이 어긋나지 않는다."""
    return pd.concat(series, axis=1, join="inner").dropna()


def main() -> None:
    comb = read_sheet(COMBINED)
    krx = read_sheet(KRX_SHEET)

    k200 = column(comb, "KOSPI200 종가")
    kosdaq = column(comb, "KOSDAQ 종가")
    vkospi = column(comb, "VKOSPI")
    iv_all = column(comb, "내재변동성 전체")
    msci_usa = column(comb, "MSCI USA")

    print("[0] 열별 기간")
    for name, df in (("통합 파일", comb), ("KRX 파일", krx)):
        for c in df.columns:
            s = pd.to_numeric(df[c], errors="coerce").dropna()
            print(f"    {name} | {c} | {s.index.min().date()} ~ {s.index.max().date()} | {len(s)}일")

    lv = joined(kosdaq, ecos("kosdaq_index"))
    gap = (lv.iloc[:, 0] - lv.iloc[:, 1]).abs()
    off = gap[gap > 0.005]
    print(f"[1] KOSDAQ, KRX vs ECOS: 공통 {len(lv)}일 중 값이 다른 날 {len(off)}일 {[d.date().isoformat() for d in off.index]}")

    kospi = ecos("kospi_index")
    r = np.log(joined(k200, kospi)).diff().dropna()
    print(f"[2] KOSPI200(KRX) vs KOSPI(ECOS) 일간 로그수익률 상관 {r.corr().iloc[0, 1]:.3f} (n={len(r)})")

    lv = joined(msci_usa, fred("SP500"))
    r = np.log(lv).diff().dropna()
    print(f"[3] MSCI USA vs S&P 500(FRED) 일간 로그수익률 상관 {r.corr().iloc[0, 1]:.3f} (n={len(r)}, {lv.index[0].date()}부터)")

    for key_c, key_k in (("내재변동성 전체", "평균내재변동성_전체"), ("내재변동성 콜", "평균내재변동성_CALL"),
                         ("내재변동성 풋", "평균내재변동성_PUT")):
        lv = joined(column(comb, key_c), column(krx, key_k))
        print(f"[4] {key_c}, 두 파일 비교: 공통 {len(lv)}일, 최대 차이 {(lv.iloc[:, 0] - lv.iloc[:, 1]).abs().max():.4f}")

    lv = joined(vkospi, iv_all)
    print(f"[5] VKOSPI vs 평균 내재변동성(전체) 수준 상관 {lv.corr().iloc[0, 1]:.3f} (n={len(lv)})")

    ch = joined(k200.rename("k200"), kospi.rename("kospi")).pct_change().dropna()
    big = ch[ch["k200"].abs() > 0.08]
    print(f"[6] KOSPI200 하루 변동 8% 초과 {len(big)}일과 같은 날 ECOS KOSPI 변동")
    for d, row in big.iterrows():
        print(f"    {d.date()} KOSPI200 {row.k200:+.1%} / KOSPI {row.kospi:+.1%}")


if __name__ == "__main__":
    main()
