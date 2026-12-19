"""读取用户上传的 Excel，并把检测结果写回 Excel。"""
from io import BytesIO

import pandas as pd
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

PROB_COL = "AI生成概率"
VERDICT_COL = "检测结论"
REASON_COL = "判断依据（大模型）"

_REVIEW_HINTS = ("评论", "评价", "内容", "review", "comment", "text", "리뷰", "후기", "내용", "댓글")


def _mean_length(column):
    texts = column.dropna().astype(str)
    return texts.str.len().mean() if len(texts) else 0


def read_excel(file):
    """读取第一个工作表，去掉整行为空的行。"""
    df = pd.read_excel(file, dtype=object).dropna(how="all").reset_index(drop=True)
    df.columns = [str(c) for c in df.columns]
    return df


def guess_review_column(df):
    """按列名猜评论所在的列；猜不到就选平均文字最长的列。"""
    for hint in _REVIEW_HINTS:
        for col in df.columns:
            if hint in col.lower():
                return col
    return max(df.columns, key=lambda c: _mean_length(df[c]))


def to_excel_bytes(df):
    """把结果表保存成 Excel，返回可供下载的字节。"""
    df = df.map(lambda v: ILLEGAL_CHARACTERS_RE.sub("", v) if isinstance(v, str) else v)
    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="检测结果")
        sheet = writer.sheets["检测结果"]
        sheet.freeze_panes = "A2"
        for i, col in enumerate(df.columns, start=1):
            letter = get_column_letter(i)
            header, *cells = sheet[letter]
            header.font = Font(bold=True)
            header.fill = PatternFill("solid", fgColor="DDEBF7")
            width = max(len(col) * 2 + 2, _mean_length(df[col]) * 1.5)
            sheet.column_dimensions[letter].width = min(max(width, 12), 60)
            for cell in cells:
                cell.alignment = Alignment(wrap_text=True, vertical="top")
                if col == PROB_COL:
                    cell.number_format = "0.00%"
                elif cell.data_type == "f":  # 以 = 开头的评论按普通文字保存，不当成公式执行
                    cell.data_type = "s"
    return buffer.getvalue()
