"""블룸버그 BDH 수식이 걸린 KOSPI200 내재변동성 표면 다운로드 템플릿을 만든다.

실행: uv run --no-project --with openpyxl python scripts/make_bloomberg_template.py
결과: templates/bloomberg_template.xlsx

블룸버그 터미널과 엑셀 애드인이 있는 컴퓨터에서 열면 BDH 수식이 데이터를 채운다.

- 블룸버그에서는 변동성 표면만 받는다. 나머지 시리즈는 KRX, ECOS, FRED, MSCI에서 받는다
  (docs/data.md 5절).
- 수식 하나에 필드 하나만 건다. 필드 여러 개를 한 수식에 걸면, 그중 하나가 KOSPI2에 없을 때
  묶음 전체가 '#N/A Field Not Applicable'로 막힐 수 있다.
- 만기별로 시트를 나눈다. 데이터 한도에 걸리면 시트 하나씩 나눠 받을 수 있다.
- 수식은 '_xll.BDH'로 쓴다. 엑셀은 애드인(XLL) 함수를 파일 안에 '_xll.' 접두어를 붙여
  저장하므로, 접두어 없이 쓰면 열 때 #NAME?이 날 수 있다.
  근거: https://github.com/jmcnamara/XlsxWriter/issues/756
- 종료일은 고정 날짜다. TODAY() 같은 휘발성 함수를 쓰면 셀을 고칠 때마다 BDH가 전부 다시 돈다.
- 필드 이름(…_IMPVOL_…%MNY_DF)은 터미널에서 확인하지 못한 추정값이다. 맞지 않으면
  각 시트 4행의 파란 칸을 고친다.
"""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.workbook.defined_name import DefinedName
from openpyxl.workbook.properties import CalcProperties

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "templates" / "bloomberg_template.xlsx"

SECURITY = "KOSPI2 Index"
START = date(2002, 1, 1)
END = date(2026, 12, 15)  # 만든 날의 전 영업일. 받는 날의 전 영업일로 바꿔 쓴다.

# (필드 접두어, 시트 이름)
MATURITIES = [
    ("30DAY", "30일"),
    ("60DAY", "60일"),
    ("3MTH", "3개월"),
    ("6MTH", "6개월"),
    ("12MTH", "12개월"),
]
MONEYNESS = ["80.0", "90.0", "95.0", "100.0", "105.0", "110.0", "120.0"]

BLUE = "0000FF"
YELLOW = PatternFill("solid", fgColor="FFFF00")
HEADER = PatternFill("solid", fgColor="E7E6E6")
DATE_FORMAT = "yyyy-mm-dd"
HANGUL = re.compile(r"[가-힣]")


def put(ws, ref, value, *, bold=False, color=None, size=None, fill=None, fmt=None):
    """값을 쓰고 글꼴을 맞춘다. 한글이 있으면 맑은 고딕, 아니면 Arial."""
    cell = ws[ref]
    cell.value = value
    text = value if isinstance(value, str) else ""
    name = "맑은 고딕" if HANGUL.search(text) else "Arial"
    cell.font = Font(name=name, bold=bold, color=color, size=size)
    if fill is not None:
        cell.fill = fill
    if fmt is not None:
        cell.number_format = fmt
    return cell


def col(index: int) -> str:
    return get_column_letter(index)


def build_guide(ws) -> None:
    ws.title = "안내"
    ws.column_dimensions["A"].width = 3
    ws.column_dimensions["B"].width = 16
    ws.column_dimensions["C"].width = 16
    ws.column_dimensions["D"].width = 60

    put(ws, "B1", "블룸버그 KOSPI200 내재변동성 표면 다운로드 템플릿", bold=True, size=14)

    put(ws, "B3", "설정", bold=True)
    put(ws, "B4", "시작일")
    put(ws, "C4", START, color=BLUE, fill=YELLOW, fmt=DATE_FORMAT)
    put(ws, "D4", "데이터를 받기 시작할 날짜")
    put(ws, "B5", "종료일")
    put(ws, "C5", END, color=BLUE, fill=YELLOW, fmt=DATE_FORMAT)
    put(ws, "D5", "받을 마지막 날짜. 받는 날의 전 영업일로 바꾼다.")
    put(ws, "B6", "증권")
    put(ws, "C6", SECURITY, color=BLUE, fill=YELLOW)
    put(ws, "D6", "TODAY() 같은 함수는 넣지 않는다. 셀을 고칠 때마다 BDH가 전부 다시 돈다.")

    lines = [
        ("구성", None),
        ("", "만기 시트 5개(30일, 60일, 3개월, 6개월, 12개월) × 머니니스 7개(80~120%) = 수식 35개."),
        ("", "수식 하나에 필드 하나다. 블록마다 왼쪽 열이 날짜, 오른쪽 열이 값이다."),
        (None, None),
        ("쓰는 순서", None),
        ("1.", "블룸버그에 로그인하고, 엑셀에 Bloomberg 탭이 보이는 상태에서 이 파일을 연다."),
        ("", "위쪽에 '보호된 보기' 줄이 뜨면 [편집 사용]을 누른다. 보호된 보기에서는 수식이 돌지 않는다."),
        ("2.", "시트마다 '#N/A Requesting Data' 표시가 모두 사라질 때까지 기다린다."),
        ("3.", "'#N/A Invalid Field'가 뜬 블록은 필드 이름이 틀린 것이다. FLDS에서 이름을 찾아 그 시트 4행 파란 칸을 고친다."),
        ("", "'#N/A Field Not Applicable'인 블록은 KOSPI2에 그 필드가 없다는 뜻이다. 그대로 둔다."),
        ("4.", "다 뜨면 [다른 이름으로 저장]으로 새 파일을 만든다. 예: bloomberg_surface_20261216.xlsx. 이 템플릿은 그대로 둔다."),
        ("5.", "새 파일의 만기 시트마다 전체 선택(Ctrl+A) → 복사 → [값으로 붙여넣기] 한 뒤 저장한다."),
        ("", "블룸버그가 없는 컴퓨터에서는 수식이 계산되지 않기 때문이다."),
        ("6.", "값으로 바꾼 파일을 프로젝트의 data/raw/bloomberg/ 폴더에 넣는다."),
        (None, None),
        ("문제가 생기면", None),
        ("#NAME?", "Bloomberg 탭이 보이는지 확인한다. 파일을 연 뒤에 애드인이 켜졌다면 파일을 닫고 다시 연다."),
        ("", "그래도 뜨면 그 시트에서 Ctrl+H → 찾을 내용 '_xll.', 바꿀 내용은 비우고 [모두 바꾸기]."),
        ("", "바꿀 것이 없다고 나오면 찾을 내용 '=', 바꿀 내용 '='로 [모두 바꾸기]. 수식이 다시 입력되며 블룸버그 함수로 인식된다."),
        ("첫 칸만 채워짐", "수식 앞에 '@'가 붙었는지 본다. 붙었으면 그 시트에서 Ctrl+H로 '@'를 빈칸으로 [모두 바꾸기]."),
        ("Invalid Security", "'#N/A Invalid Security'는 증권 이름이 틀린 것이다. 터미널에서 확인해 이 시트 C6을 고친다."),
        ("한도 초과", "'#N/A Limit', '#N/A Mth Lmt', '#N/A Review (Capacity)'는 데이터 한도 메시지다."),
        ("", "다음 날 시트 하나씩 받는다. 받을 시트만 남기고 나머지 만기 시트는 지운 사본으로 받아도 된다."),
        (None, None),
        ("칸 색 구분", None),
        ("노란 칸", "직접 고칠 수 있는 설정: 시작일, 종료일, 증권."),
        ("파란 글씨", "입력값: 날짜, 증권, 필드 이름. 틀렸으면 고친다."),
        ("검은 글씨", "수식. 고치지 않는다."),
        (None, None),
        ("결과 형식", None),
        ("", "블록마다 왼쪽 열은 날짜(예: 2002-01-02), 오른쪽 열은 내재변동성(%)이다."),
        ("", "필드마다 시작 날짜가 다를 수 있다. 맞추는 건 코드에서 하니 그대로 둔다."),
        (None, None),
        ("주의", None),
        ("", "블룸버그 데이터를 회사 밖 기기로 옮겨도 되는지 회사 규정을 먼저 확인한다."),
        ("", "회사 PC에서 저장한 파일은 문서보안으로 암호화될 수 있다. 반출 절차를 거친다."),
    ]
    row = 8
    for label, text in lines:
        if label is not None:
            put(ws, f"B{row}", label, bold=text is None)
            if text:
                put(ws, f"C{row}", text)
        row += 1


def build_maturity(ws, code: str, label: str) -> None:
    ws.title = label
    put(ws, "A1", f"KOSPI200 옵션 내재변동성, 고정 만기 {label} ({code})", bold=True)
    for j, m in enumerate(MONEYNESS):
        c0 = 1 + j * 3
        d, v = col(c0), col(c0 + 1)
        put(ws, f"{d}3", f"머니니스 {m.split('.')[0]}%", bold=True)
        put(ws, f"{d}4", "날짜", bold=True, fill=HEADER)
        put(ws, f"{v}4", f"{code}_IMPVOL_{m}%MNY_DF", color=BLUE, fill=HEADER)
        put(ws, f"{d}5", f"=_xll.BDH(Security,{v}4,StartDate,EndDate)", fmt=DATE_FORMAT)
        ws.column_dimensions[d].width = 11
        ws.column_dimensions[d].number_format = DATE_FORMAT
        ws.column_dimensions[v].width = 27
        ws.column_dimensions[col(c0 + 2)].width = 2
    ws.freeze_panes = "A5"


def add_name(wb: Workbook, name: str, ref: str) -> None:
    defined = DefinedName(name, attr_text=ref)
    try:
        wb.defined_names.add(defined)
    except AttributeError:  # openpyxl 3.0
        wb.defined_names.append(defined)


def main() -> None:
    wb = Workbook()
    build_guide(wb.active)
    for code, label in MATURITIES:
        build_maturity(wb.create_sheet(), code, label)
    add_name(wb, "StartDate", "'안내'!$C$4")
    add_name(wb, "EndDate", "'안내'!$C$5")
    add_name(wb, "Security", "'안내'!$C$6")
    wb.calculation = CalcProperties(fullCalcOnLoad=True)
    wb.active = 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    wb.save(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
