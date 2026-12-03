"""Convert Supplement/GapJumpVault-Small.xlsx to a UTF-8 csv (server has no openpyxl)."""
import csv, sys, openpyxl
wb = openpyxl.load_workbook(sys.argv[1], data_only=True)
ws = wb.worksheets[0]
with open(sys.argv[2], "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    for row in ws.iter_rows(values_only=True):
        w.writerow(["" if c is None else c for c in row])
print(ws.max_row, ws.max_column, [s.title for s in wb.worksheets])
