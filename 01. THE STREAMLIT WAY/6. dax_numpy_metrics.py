import json
import os
import sys
import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
CLEAN_CSV = os.path.join(PROJECT_DIR, "3. Cleaned_Mobile_Sales.csv")
OUT_JSON = os.path.join(PROJECT_DIR, "5. Mobile_Sales_Summary.json")


def calculate_kpis():
    df = pd.read_csv(CLEAN_CSV)
    completeness = round(float(1.0 - df.isna().sum().sum() / max(df.size, 1)) * 100.0, 2)
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_summary = {}
    for col in num_cols[:8]:
        s = df[col].dropna()
        if len(s):
            numeric_summary[col] = {
                "sum": round(float(s.sum()), 2),
                "mean": round(float(s.mean()), 2),
                "median": round(float(s.median()), 2),
                "min": round(float(s.min()), 2),
                "max": round(float(s.max()), 2),
            }
    summary = {
        "total_records": int(len(df)),
        "total_columns": int(len(df.columns)),
        "completeness_pct": completeness,
        "numeric_kpis": numeric_summary,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Calculated KPIs on {len(df):,} rows (completeness {completeness}%) -> {os.path.basename(OUT_JSON)}")


if __name__ == "__main__":
    calculate_kpis()
