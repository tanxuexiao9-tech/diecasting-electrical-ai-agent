"""Unstructured Shift-Log to Structured Excel Maintenance & Spare-Parts Ledger.

Uses real LLM JSON structured extraction to convert messy WeChat/notebook
maintenance logs into a standardized Excel workbook (.xlsx) with automatic
low-stock spare part alerts and downtime summary statistics.
"""

import json
import os
import re
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side


EXTRACTION_SYSTEM_PROMPT = """你是一名工业设备维保数据整理工程师。请将用户输入的杂乱现场交接班/维修记录，严格提取为 JSON 对象。
返回格式必须严格遵守以下 JSON 结构（不要输出任何额外解释）：
{
  "records": [
    {
      "date_shift": "日期与班次，如 2026-11-27 早班（未提及填空字符串）",
      "equipment_id": "设备/工位编号，如 3号压铸机",
      "symptom": "故障现象简述",
      "root_cause_action": "排查原因与处置措施",
      "downtime_min": 0,
      "terminals": "涉及端子/线号（未提及填 -）",
      "spare_part": "更换或领用的备件名称与型号（未提及填 -）",
      "qty_used": 0,
      "stock_left": -1
    }
  ]
}
注意：downtime_min、qty_used 为数字；若文本未提及剩余库存，stock_left 填 -1。"""


def extract_records_with_llm(raw_text, llm_client):
    content = llm_client.chat(
        EXTRACTION_SYSTEM_PROMPT,
        f"请解析以下现场交接班维修记录：\n\n{raw_text}",
        temperature=0.0,
        json_mode=True,
    )
    # Strip markdown fences if model wraps JSON
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip())
    data = json.loads(cleaned)
    return data.get("records", [])


def export_records_to_excel(records, out_xlsx="output/maintenance_ledger.xlsx"):
    os.makedirs(os.path.dirname(out_xlsx) or ".", exist_ok=True)
    wb = Workbook()
    ws = wb.active
    ws.title = "设备维保与备件台账"

    headers = [
        "序号", "日期/班次", "设备编号", "故障现象", "排查原因与处置",
        "停机耗时(min)", "涉及端子/线号", "消耗备件及型号", "领用数量", "剩余库存", "库存状态预警"
    ]
    ws.append(headers)

    header_fill = PatternFill("solid", fgColor="991B1B")
    header_font = Font(name="Microsoft YaHei", size=10, bold=True, color="FFFFFF")
    body_font = Font(name="Microsoft YaHei", size=10, color="1F2937")
    warn_fill = PatternFill("solid", fgColor="FEE2E2")
    warn_font = Font(name="Microsoft YaHei", size=10, bold=True, color="991B1B")
    thin = Side(style="thin", color="D1D5DB")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    for col_idx in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = border
    ws.row_dimensions[1].height = 24

    total_downtime = 0
    low_stock_count = 0

    for idx, rec in enumerate(records, start=1):
        dt = rec.get("downtime_min", 0) or 0
        try:
            dt = float(dt)
        except (TypeError, ValueError):
            dt = 0
        total_downtime += dt

        stock = rec.get("stock_left", -1)
        try:
            stock = int(stock)
        except (TypeError, ValueError):
            stock = -1

        if stock >= 0 and stock <= 2:
            alert = "低库存：请补货"
            low_stock_count += 1
        elif stock > 2:
            alert = "库存正常"
        else:
            alert = "未登记库存"

        row_vals = [
            idx,
            rec.get("date_shift", ""),
            rec.get("equipment_id", ""),
            rec.get("symptom", ""),
            rec.get("root_cause_action", ""),
            dt,
            rec.get("terminals", "-"),
            rec.get("spare_part", "-"),
            rec.get("qty_used", 0),
            stock if stock >= 0 else "-",
            alert,
        ]
        ws.append(row_vals)
        r_num = idx + 1
        for c_idx in range(1, len(headers) + 1):
            c = ws.cell(row=r_num, column=c_idx)
            c.font = body_font
            c.border = border
            c.alignment = Alignment(
                horizontal="center" if c_idx in (1, 6, 9, 10, 11) else "left",
                vertical="center",
                wrap_text=True,
            )
            if c_idx == 11 and alert.startswith("低库存"):
                c.fill = warn_fill
                c.font = warn_font

    # Summary Row
    sum_row = len(records) + 2
    ws.cell(row=sum_row, column=1, value="汇总")
    ws.cell(row=sum_row, column=2, value=f"共 {len(records)} 条维保记录")
    ws.cell(row=sum_row, column=6, value=f"=SUM(F2:F{sum_row - 1})" if records else 0)
    ws.cell(row=sum_row, column=11, value=f"低库存预警：{low_stock_count} 项")
    sum_fill = PatternFill("solid", fgColor="F3F4F6")
    for c_idx in range(1, len(headers) + 1):
        c = ws.cell(row=sum_row, column=c_idx)
        c.fill = sum_fill
        c.font = Font(name="Microsoft YaHei", size=10, bold=True, color="111827")
        c.border = border
        c.alignment = Alignment(horizontal="center" if c_idx in (1, 6, 11) else "left", vertical="center")

    col_widths = [6, 18, 14, 24, 30, 14, 16, 22, 10, 10, 16]
    for i, w in enumerate(col_widths, start=1):
        ws.column_dimensions[ws.cell(row=1, column=i).column_letter].width = w

    wb.save(out_xlsx)
    return {
        "path": os.path.abspath(out_xlsx),
        "count": len(records),
        "total_downtime_min": total_downtime,
        "low_stock_count": low_stock_count,
    }
