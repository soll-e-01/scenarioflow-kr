"""공개 데이터(ECOS, FRED)를 받아 data/raw/에 받은 그대로 저장한다.

실행: uv run --no-project --with certifi python scripts/fetch_public_data.py
필요: 프로젝트 루트 .env 에 ECOS_API_KEY=<ECOS Open API 인증키> (.env 는 git 제외)
결과: data/raw/ecos/ecos_<통계표>_<항목>_<이름>.csv, data/raw/fred/fred_<ID>_<이름>.csv

인증키는 출력하지 않는다. ECOS API는 키를 URL 경로에 넣으므로 오류 메시지에 URL을 싣지 않는다.
"""

from __future__ import annotations

import csv
import json
import os
import ssl
import sys
import time
import urllib.request
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
START = "20000101"
PAGE = 10000

# (통계표, 항목 코드, 파일 이름). 코드 근거는 docs/data.md 2-2절.
ECOS_SERIES = [
    ("731Y003", "0000003", "usdkrw_close1530"),
    ("817Y002", "010200000", "ktb_3y"),
    ("817Y002", "010210000", "ktb_10y"),
    ("817Y002", "010300000", "corp_aa-_3y"),
    ("817Y002", "010320000", "corp_bbb-_3y"),
    ("817Y002", "010502000", "cd_91d"),
    # 주식시장(일) 외국인 순매수(유가증권시장), 억원, 2003-01-02부터. KRX [12008] 점검용.
    ("802Y001", "0030000", "kospi_foreign_netbuy"),
    # 주식시장(일) KOSPI·KOSDAQ 지수. KRX 지수 파일을 받기 전까지 국내주식으로 쓴다.
    ("802Y001", "0001000", "kospi_index"),
    ("802Y001", "0089000", "kosdaq_index"),
]

# (FRED ID, 파일 이름). 블룸버그를 쓸 수 없어 해외 변수를 FRED로 대신 받는다(2026-12-16 결정).
FRED_SERIES = [
    ("DTB3", "us_tbill_3m"),  # 환헤지 비용
    ("DGS2", "ust_2y"),  # USGG2YR 대체
    ("DGS10", "ust_10y"),  # USGG10YR 대체
    ("VIXCLS", "vix"),  # VIX 대체, 원천 CBOE
    ("NIKKEI225", "nikkei225"),  # NKY 대체, 원천 닛케이
    ("NASDAQ100", "nasdaq100"),  # SOX 대체(기술주 요인)
    ("DCOILWTICO", "wti_spot"),  # CL1 대체, 원천 EIA 현물
    ("DEXJPUS", "jpy_per_usd"),  # USDJPY 대체, 연준 H.10
    ("DEXCHUS", "cny_per_usd"),  # USDCNH 대체(역내 위안)
    ("DEXUSEU", "usd_per_eur"),  # 이하 6개 통화로 DXY를 ICE 공식대로 재계산
    ("DEXUSUK", "usd_per_gbp"),
    ("DEXCAUS", "cad_per_usd"),
    ("DEXSDUS", "sek_per_usd"),
    ("DEXSZUS", "chf_per_usd"),
    ("DTWEXBGS", "usd_broad_index"),  # 연준 광의 달러지수(2006~), 재계산 DXY 점검용
    ("SP500", "sp500"),  # 최근 10년만 제공. MSCI USA 점검용
]


def ssl_context() -> ssl.SSLContext:
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


CTX = ssl_context()


def get(url: str, label: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "research-data-fetch"})
    try:
        with urllib.request.urlopen(req, timeout=60, context=CTX) as resp:
            return resp.read()
    except Exception as exc:  # URL에 키가 있으므로 예외 종류만 남긴다
        raise RuntimeError(f"{label}: 요청 실패 ({type(exc).__name__})") from None


def load_key() -> str:
    key = os.environ.get("ECOS_API_KEY", "")
    env = ROOT / ".env"
    if not key and env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("ECOS_API_KEY="):
                key = line.split("=", 1)[1].strip()
    if not key:
        sys.exit("ECOS_API_KEY가 없다. 프로젝트 루트 .env에 ECOS_API_KEY=... 를 넣는다.")
    return key


def fetch_ecos(key: str, stat: str, item: str, end: str) -> list[dict]:
    rows: list[dict] = []
    first = 1
    while True:
        last = first + PAGE - 1
        url = (
            f"https://ecos.bok.or.kr/api/StatisticSearch/{key}/json/kr/"
            f"{first}/{last}/{stat}/D/{START}/{end}/{item}"
        )
        data = json.loads(get(url, f"ECOS {stat}/{item}"))
        if "StatisticSearch" not in data:
            result = data.get("RESULT", {})
            raise RuntimeError(f"ECOS {stat}/{item}: {result.get('CODE')} {result.get('MESSAGE')}")
        block = data["StatisticSearch"]
        rows.extend(block["row"])
        if last >= int(block["list_total_count"]):
            return rows
        first = last + 1
        time.sleep(0.5)


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    # 인자로 ecos 또는 fred를 주면 그 출처만 받는다. 없으면 둘 다.
    sections = set(sys.argv[1:]) or {"ecos", "fred"}
    end = date.today().strftime("%Y%m%d")
    (RAW / "ecos").mkdir(parents=True, exist_ok=True)
    (RAW / "fred").mkdir(parents=True, exist_ok=True)

    key = load_key() if "ecos" in sections else ""
    for stat, item, name in ECOS_SERIES if "ecos" in sections else []:
        rows = fetch_ecos(key, stat, item, end)
        path = RAW / "ecos" / f"ecos_{stat}_{item}_{name}.csv"
        write_csv(path, rows)
        head = rows[0]
        print(
            f"{path.relative_to(ROOT)}: {len(rows)}행 {head['TIME']}~{rows[-1]['TIME']} "
            f"{head['ITEM_NAME1']} ({head['UNIT_NAME']})"
        )
        time.sleep(0.5)

    for sid, name in FRED_SERIES if "fred" in sections else []:
        path = RAW / "fred" / f"fred_{sid}_{name}.csv"
        try:
            body = get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}", f"FRED {sid}")
        except RuntimeError as exc:
            print(f"{path.relative_to(ROOT)}: 실패 ({exc})", flush=True)
            continue
        path.write_bytes(body)
        lines = body.decode("utf-8").strip().splitlines()
        print(
            f"{path.relative_to(ROOT)}: {len(lines) - 1}행 "
            f"{lines[1].split(',')[0]}~{lines[-1].split(',')[0]}",
            flush=True,
        )


if __name__ == "__main__":
    main()
