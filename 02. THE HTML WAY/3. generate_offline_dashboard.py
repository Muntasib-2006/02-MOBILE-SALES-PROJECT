import json
import os
import re
import sys
import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
LOCAL_CSV = os.path.join(PROJECT_DIR, "1. Cleaned_Mobile_Sales.csv")
PIPE_CSV = os.path.normpath(os.path.join(PROJECT_DIR, "..", "01. THE STREAMLIT WAY", "3. Cleaned_Mobile_Sales.csv"))
CLEANED_CSV = PIPE_CSV if os.path.exists(PIPE_CSV) else LOCAL_CSV
HTML_OUT = os.path.join(PROJECT_DIR, "2. Mobile_Sales_Dashboard.html")
DATA_PATTERN = re.compile(r"const rawDataset\s*=\s*\[.*?\];", re.DOTALL)


def _safe(v):
    if isinstance(v, float) and np.isnan(v):
        return ""
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def generate_offline_html():
    df = pd.read_csv(CLEANED_CSV)
    if not os.path.exists(LOCAL_CSV) or CLEANED_CSV != LOCAL_CSV:
        df.to_csv(LOCAL_CSV, index=False, encoding="utf-8-sig")
    with open(HTML_OUT, encoding="utf-8") as f:
        html = f.read()
    records = [{k: _safe(v) for k, v in row.items()} for row in df.to_dict(orient="records")]
    payload = "const rawDataset = " + json.dumps(records, ensure_ascii=False) + ";"
    updated, count = DATA_PATTERN.subn(lambda _m: payload, html, count=1)
    if count != 1:
        raise RuntimeError("Could not locate `const rawDataset = [...]` in HTML.")
    with open(HTML_OUT, "w", encoding="utf-8") as f:
        f.write(updated)
    print(f"Baked {len(df):,} rows into {os.path.basename(HTML_OUT)}")


if __name__ == "__main__":
    generate_offline_html()
