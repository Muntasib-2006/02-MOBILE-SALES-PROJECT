# =============================================================================
# PROCESS STEP 03 of 11 - Bake the 3,835 transaction rows into the HTML dashboard
# =============================================================================
"""
Transaction-Data Baker for THE ULTIMATE CHATBOT DASHBOARD (Mobile Sales)
=======================================================================
The HTML dashboard is authored first (`2. Mobile_Sales_RAG_Dashboard.html`).
This script only refreshes its data: it reads the canonical cleaned CSV
(`THE STREAMLIT WAY/3. Cleaned_Mobile_Sales.csv` or `THE HTML WAY/1. Cleaned_Mobile_Sales.csv`)
and replaces `const rawDataset = [...];` inside that HTML, so Tab 1 always
stays 100% synced with the dataset without touching the layout.
"""

import csv
import json
import os
import re

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))
STREAMLIT_CSV = os.path.join(PROJECT_ROOT, "01. THE STREAMLIT WAY", "3. Cleaned_Mobile_Sales.csv")
HTML_CSV = os.path.join(PROJECT_ROOT, "02. THE HTML WAY", "1. Cleaned_Mobile_Sales.csv")
LEGACY_ST_CSV = os.path.join(PROJECT_ROOT, "THE STREAMLIT WAY", "3. Cleaned_Mobile_Sales.csv")
LEGACY_HTML_CSV = os.path.join(PROJECT_ROOT, "THE HTML WAY", "1. Cleaned_Mobile_Sales.csv")
CLEANED_CSV = next(
    (p for p in (STREAMLIT_CSV, HTML_CSV, LEGACY_ST_CSV, LEGACY_HTML_CSV) if os.path.exists(p)),
    STREAMLIT_CSV,
)
HTML_OUT = os.path.join(BASE_DIR, "2. Mobile_Sales_RAG_Dashboard.html")

DATA_PATTERN = re.compile(r"const rawDataset\s*=\s*\[.*?\];", re.DOTALL)


def _coerce_row(row: dict) -> dict:
    out = {}
    int_fields = {
        "Transaction_ID",
        "Date_Key",
        "Year",
        "Month_Number",
        "Day_Of_Month",
        "Units_Sold",
        "Customer_Age",
        "Customer_Rating",
    }
    float_fields = {"Price_Per_Unit", "Total_Sales_Amount"}
    for k, v in row.items():
        if v is None or v == "":
            out[k] = ""
        elif k in int_fields:
            try:
                out[k] = int(float(v))
            except Exception:
                out[k] = v
        elif k in float_fields:
            try:
                out[k] = float(v)
            except Exception:
                out[k] = ""
        else:
            out[k] = v
    return out


def compile_dashboard() -> int:
    with open(CLEANED_CSV, "r", encoding="utf-8-sig", newline="") as f:
        records = [_coerce_row(r) for r in csv.DictReader(f)]

    with open(HTML_OUT, "r", encoding="utf-8") as f:
        html = f.read()

    payload = "const rawDataset = " + json.dumps(records, ensure_ascii=False) + ";"
    updated, count = DATA_PATTERN.subn(lambda _m: payload, html, count=1)
    if count != 1:
        raise RuntimeError(
            "Could not locate `const rawDataset = [...];` placeholder in "
            "2. Mobile_Sales_RAG_Dashboard.html"
        )

    with open(HTML_OUT, "w", encoding="utf-8") as f:
        f.write(updated)

    print(f"Compiled {len(records):,} transaction records from {CLEANED_CSV} into {HTML_OUT}")
    return len(records)


if __name__ == "__main__":
    compile_dashboard()
