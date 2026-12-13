"""Build the Excel business-analysis workbook.

The workbook is a working model, not a screenshot of results: assumption cells
drive live formulas, so a recruiter can change the e-mail cost or margin and see
the targeting economics recalculate.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from marketlift.config import Settings

HEADER_FILL = PatternFill("solid", fgColor="1F4E79")
HEADER_FONT = Font(color="FFFFFF", bold=True, size=10)
TITLE_FONT = Font(bold=True, size=14, color="1F4E79")
NOTE_FONT = Font(italic=True, size=9, color="595959")
INPUT_FILL = PatternFill("solid", fgColor="FFF2CC")
THIN = Side(style="thin", color="BFBFBF")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)


def _header(ws, row: int, values: list[str], start_col: int = 1) -> None:
    for i, v in enumerate(values):
        c = ws.cell(row=row, column=start_col + i, value=v)
        c.fill = HEADER_FILL
        c.font = HEADER_FONT
        c.alignment = Alignment(wrap_text=True, vertical="center")
        c.border = BORDER


def _autosize(ws, min_width: int = 10, max_width: int = 42) -> None:
    for col in ws.columns:
        letter = get_column_letter(col[0].column)
        longest = max((len(str(c.value)) for c in col if c.value is not None), default=min_width)
        ws.column_dimensions[letter].width = min(max(longest + 2, min_width), max_width)


def build(settings: Settings) -> Path:
    tab = settings.paths.resolve(settings.paths.tables_dir)
    art = settings.paths.resolve(settings.paths.artifacts_dir)
    out_path = settings.paths.resolve("excel/MarketLift_Business_Analysis.xlsx")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    customers = pd.read_parquet(settings.paths.resolve(settings.data.parquet_path))
    arm = pd.read_csv(tab / "04_arm_outcomes.csv")
    seg = pd.read_csv(tab / "05_response_by_value_tier.csv")
    models = pd.read_csv(tab / "12_model_comparison.csv")
    uplift = pd.read_csv(tab / "13_uplift_model_comparison.csv")
    strategy = pd.read_csv(tab / "16_strategy_comparison.csv")
    sens_net = pd.read_csv(tab / "18_sensitivity_net.csv", index_col=0)
    policy = json.loads((art / "policy_results.json").read_text())
    stats = json.loads((art / "stats_results.json").read_text())
    eda = json.loads((art / "eda_summary.json").read_text())

    wb = Workbook()

    # ------------------------------------------------------------------ #
    ws = wb.active
    ws.title = "Read me"
    ws["A1"] = "MarketLift - Business Analysis Workbook"
    ws["A1"].font = TITLE_FONT
    lines = [
        ("Source", "Hillstrom MineThatData e-mail experiment (2008): 64,000 customers, "
                   "randomised into men's e-mail, women's e-mail and no e-mail."),
        ("Purpose", "Translate a randomised marketing experiment into targeting and budget decisions."),
        ("Sheets", "Experiment: measured arm outcomes. Segments: value-tier response. Models: response "
                   "and uplift model comparison. Targeting: live economics model. Sensitivity: cost and "
                   "margin stress test. Data dictionary: field definitions."),
        ("How to use", "Change the yellow cells on 'Targeting' (cost per e-mail, margin, AOV, reach). "
                       "Every downstream figure recalculates."),
        ("Honesty note", "Measured results come from the randomised test set. Financial figures depend "
                         "on the stated assumptions and are labelled as such."),
        ("Reproduce", "python -m marketlift.pipeline --stage all"),
    ]
    r = 3
    for k, v in lines:
        ws.cell(row=r, column=1, value=k).font = Font(bold=True)
        ws.cell(row=r, column=2, value=v).alignment = Alignment(wrap_text=True, vertical="top")
        r += 1
    ws.column_dimensions["A"].width = 16
    ws.column_dimensions["B"].width = 110

    # ------------------------------------------------------------------ #
    ws = wb.create_sheet("Experiment")
    ws["A1"] = "Measured arm outcomes (all 64,000 customers)"
    ws["A1"].font = TITLE_FONT
    ws["A3"] = "Arm"; ws["B3"] = "Customers"; ws["C3"] = "Conversions"; ws["D3"] = "Conversion rate"
    ws["E3"] = "Revenue (USD)"; ws["F3"] = "Revenue / customer"; ws["G3"] = "Lift vs control (pp)"
    ws["H3"] = "Relative lift"
    for c in "ABCDEFGH":
        ws[f"{c}3"].fill = HEADER_FILL; ws[f"{c}3"].font = HEADER_FONT
    for i, row in arm.iterrows():
        r = 4 + i
        ws.cell(row=r, column=1, value=row["arm"])
        ws.cell(row=r, column=2, value=int(row["customers"]))
        ws.cell(row=r, column=3, value=int(row["conversions"]))
        ws.cell(row=r, column=4, value=f"=C{r}/B{r}").number_format = "0.00%"
        ws.cell(row=r, column=5, value=float(row["revenue"])).number_format = "#,##0.00"
        ws.cell(row=r, column=6, value=f"=E{r}/B{r}").number_format = "#,##0.00"
    # Control row is the reference for lift formulas.
    ws["G4"] = 0
    ws["H4"] = 0
    for i in range(1, len(arm)):
        r = 4 + i
        ws[f"G{r}"] = f"=(D{r}-$D$4)*100"
        ws[f"G{r}"].number_format = "0.00"
        ws[f"H{r}"] = f"=D{r}/$D$4-1"
        ws[f"H{r}"].number_format = "0.0%"
    note_row = 4 + len(arm) + 1
    ws.cell(row=note_row, column=1,
            value="Lift is measured against the control arm. Control row is row 4.").font = NOTE_FONT
    ws.cell(row=note_row + 1, column=1,
            value=f"Total campaign-window revenue: ${eda['campaign_revenue_total']:,.2f}; "
                  f"overall conversion rate {eda['overall_conversion_rate']:.2%}").font = NOTE_FONT
    _autosize(ws)

    # ------------------------------------------------------------------ #
    ws = wb.create_sheet("Segments")
    ws["A1"] = "Conversion rate by historical-value tier and arm"
    ws["A1"].font = TITLE_FONT
    tiers = ["Low", "Mid", "High", "Top"]
    arms = ["control", "womens_email", "mens_email"]
    ws["A3"] = "Value tier"
    for j, a in enumerate(arms):
        ws.cell(row=3, column=2 + j, value=a)
    ws.cell(row=3, column=5, value="Men's lift vs control (pp)")
    for j in range(4):
        c = ws.cell(row=3, column=2 + j); c.fill = HEADER_FILL; c.font = HEADER_FONT
    for i, tier in enumerate(tiers):
        r = 4 + i
        ws.cell(row=r, column=1, value=tier)
        for j, a in enumerate(arms):
            val = seg[(seg.value_tier == tier) & (seg.arm == a)]["conv"]
            ws.cell(row=r, column=2 + j, value=float(val.iloc[0]) if len(val) else None).number_format = "0.00%"
    for i, tier in enumerate(tiers):
        r = 4 + i
        ws.cell(row=r, column=5, value=f"=(D{r}-B{r})*100").number_format = "0.00"
    ws.cell(row=10, column=1, value="Segment counts and revenue are in the 'segment_performance' "
                                    "table exported by the SQL layer.").font = NOTE_FONT
    _autosize(ws)

    # ------------------------------------------------------------------ #
    ws = wb.create_sheet("Models")
    ws["A1"] = "Model comparison on the held-out test set"
    ws["A1"].font = TITLE_FONT
    cols = ["model", "cv_pr_auc", "val_pr_auc", "test_pr_auc", "test_roc_auc", "test_log_loss"]
    _header(ws, 3, cols)
    for i, row in models.iterrows():
        r = 4 + i
        for j, c in enumerate(cols):
            v = row[c]
            ws.cell(row=r, column=1 + j, value=None if pd.isna(v) else (v if isinstance(v, str) else float(v)))
    start = 4 + len(models) + 2
    ws.cell(row=start, column=1, value="Uplift models (Qini and uplift@k on the test set)").font = Font(bold=True)
    ucols = ["strategy", "qini", "qini_ci_low", "qini_ci_high", "uplift_at_10pct", "uplift_at_20pct", "uplift_at_30pct"]
    _header(ws, start + 1, ucols)
    for i, row in uplift.iterrows():
        r = start + 2 + i
        for j, c in enumerate(ucols):
            v = row[c]
            ws.cell(row=r, column=1 + j, value=None if pd.isna(v) else (v if isinstance(v, str) else float(v)))
    ws.cell(row=start + len(uplift) + 3, column=1,
            value="Selection rule: highest validation PR-AUC. The test split is used once, for reporting."
            ).font = NOTE_FONT
    _autosize(ws)

    # ------------------------------------------------------------------ #
    ws = wb.create_sheet("Targeting")
    ws["A1"] = "Targeting economics model - edit the yellow cells"
    ws["A1"].font = TITLE_FONT
    assumptions = [
        ("Cost per e-mail (USD)", policy["assumptions"]["email_cost_usd"], "#,##0.00"),
        ("Gross margin rate", policy["assumptions"]["gross_margin_rate"], "0%"),
        ("Average order value (USD)", policy["assumptions"]["avg_order_value_usd"], "#,##0.00"),
        ("Customers in campaign", policy["test_customers"], "#,##0"),
    ]
    for i, (label, value, fmt) in enumerate(assumptions):
        r = 3 + i
        ws.cell(row=r, column=1, value=label)
        c = ws.cell(row=r, column=2, value=value)
        c.fill = INPUT_FILL
        c.number_format = fmt
        c.border = BORDER
    ws["A8"] = "Breakeven incremental conversion rate"
    ws["B8"] = "=B3/(B5*B4)"
    ws["B8"].number_format = "0.00%"

    ws["A10"] = "Strategy"
    for j, h in enumerate(["Reach %", "Incremental conv. rate", "Incremental conversions",
                           "Incremental revenue", "Gross profit", "Campaign cost",
                           "Net contribution", "ROI"]):
        c = ws.cell(row=10, column=2 + j, value=h)
        c.fill = HEADER_FILL; c.font = HEADER_FONT
    picks = strategy[strategy.strategy.isin(["everyone", "propensity", "uplift"])].reset_index(drop=True)
    for i, row in picks.iterrows():
        r = 11 + i
        ws.cell(row=r, column=1, value=row["strategy"])
        ws.cell(row=r, column=2, value=float(row["optimal_k"])).number_format = "0%"
        ws.cell(row=r, column=3, value=float(row["incr_conv_rate"])).number_format = "0.00%"
        ws.cell(row=r, column=4, value=f"=B{r}*$B$6*C{r}").number_format = "#,##0.0"
        ws.cell(row=r, column=5, value=f"=D{r}*$B$5").number_format = "#,##0.00"
        ws.cell(row=r, column=6, value=f"=E{r}*$B$4").number_format = "#,##0.00"
        ws.cell(row=r, column=7, value=f"=B{r}*$B$6*$B$3").number_format = "#,##0.00"
        ws.cell(row=r, column=8, value=f"=F{r}-G{r}").number_format = "#,##0.00"
        ws.cell(row=r, column=9, value=f"=IF(G{r}=0,\"\",H{r}/G{r})").number_format = "0.0\"x\""
    ws.cell(row=11 + len(picks) + 1, column=1,
            value="Incremental conversion rates are measured (IPW on the randomised test set). "
                  "Revenue, cost and ROI are model outputs that move with the yellow inputs."
            ).font = NOTE_FONT
    _autosize(ws)

    # ------------------------------------------------------------------ #
    ws = wb.create_sheet("Sensitivity")
    ws["A1"] = "Net contribution of the uplift strategy (USD, test-set scale)"
    ws["A1"].font = TITLE_FONT
    ws["A2"] = "Rows: cost per e-mail. Columns: gross margin rate. Static export from the pipeline."
    ws["A2"].font = NOTE_FONT
    _header(ws, 4, ["Cost per e-mail"] + list(sens_net.columns))
    for i, (idx, row) in enumerate(sens_net.iterrows()):
        r = 5 + i
        ws.cell(row=r, column=1, value=float(idx)).number_format = "#,##0.00"
        for j, v in enumerate(row.values):
            ws.cell(row=r, column=2 + j, value=float(v)).number_format = "#,##0"
    _autosize(ws)

    # ------------------------------------------------------------------ #
    ws = wb.create_sheet("Data dictionary")
    ws["A1"] = "Field definitions"
    ws["A1"].font = TITLE_FONT
    _header(ws, 3, ["Field", "Type", "Definition"])
    fields = [
        ("customer_id", "string", "Row identifier assigned at ingestion; stable across runs."),
        ("recency", "int", "Months since the customer's last purchase (1-12)."),
        ("history", "float", "12-month historical spend before the campaign (USD)."),
        ("history_segment", "category", "Spend band used by the original dataset."),
        ("mens / womens", "binary", "Whether the customer bought men's / women's merchandise before."),
        ("newbie", "binary", "Customer acquired in the last 12 months."),
        ("zip_code", "category", "Urban / Suburban / Rural."),
        ("channel", "category", "Primary purchase channel: Web, Phone, Multichannel."),
        ("arm", "category", "Randomised assignment: control, mens_email, womens_email."),
        ("treatment", "binary", "1 if the customer received any e-mail."),
        ("visit", "binary", "Visited the website within two weeks of the campaign."),
        ("conversion", "binary", "Purchased within two weeks of the campaign."),
        ("spend", "float", "Amount spent in the two-week window (USD); zero for non-converters."),
        ("value_tier", "category", "Quartile of historical spend: Low, Mid, High, Top."),
        ("split", "category", "train / val / test assignment, stratified on arm x conversion."),
    ]
    for i, row in enumerate(fields):
        for j, v in enumerate(row):
            c = ws.cell(row=4 + i, column=1 + j, value=v)
            c.alignment = Alignment(wrap_text=True, vertical="top")
    _autosize(ws)

    # Print setup: landscape, fit to one page wide, so the workbook is readable
    # when exported to PDF as well as when opened in Excel.
    for sheet in wb.worksheets:
        sheet.page_setup.orientation = "landscape"
        sheet.page_setup.fitToWidth = 1
        sheet.page_setup.fitToHeight = 0
        sheet.sheet_properties.pageSetUpPr.fitToPage = True

    # Explicit row heights on the cover sheet keep the wrapped notes readable.
    cover = wb["Read me"]
    for row in range(3, 9):
        cover.row_dimensions[row].height = 34

    wb.save(out_path)
    print(f"[excel] wrote {out_path}")
    return out_path
