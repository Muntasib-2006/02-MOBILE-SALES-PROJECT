import os
import sys
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_CSV = os.path.join(PROJECT_DIR, "1. Raw_Mobile_Sales.csv")
CLEAN_CSV = os.path.join(PROJECT_DIR, "3. Cleaned_Mobile_Sales.csv")


def clean_dataset():
    df = pd.read_csv(RAW_CSV)
    df = df.dropna(how="all").copy()
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype(str).str.strip().replace({"nan": "", "None": ""})
    df.to_csv(CLEAN_CSV, index=False, encoding="utf-8-sig")
    print(f"Cleaned {len(df):,} rows x {len(df.columns)} cols -> {os.path.basename(CLEAN_CSV)}")


if __name__ == "__main__":
    clean_dataset()
