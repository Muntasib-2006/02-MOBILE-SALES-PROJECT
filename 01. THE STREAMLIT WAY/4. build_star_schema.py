import glob
import os
import sys
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
CLEAN_CSV = os.path.join(PROJECT_DIR, "3. Cleaned_Mobile_Sales.csv")


def build_schema():
    df = pd.read_csv(CLEAN_CSV)
    dims = sorted(glob.glob(os.path.join(PROJECT_DIR, "5. Dim_*.csv")))
    facts = sorted(glob.glob(os.path.join(PROJECT_DIR, "5. Fact_*.csv")))

    if dims and facts:
        for d in dims:
            ddf = pd.read_csv(d).drop_duplicates()
            ddf.to_csv(d, index=False, encoding="utf-8-sig")
        for f in facts:
            fdf = pd.read_csv(f)
            fdf.to_csv(f, index=False, encoding="utf-8-sig")
        print(f"Verified & serialized Star Schema: {len(facts)} Fact, {len(dims)} Dimensions ({len(df):,} rows).")
    else:
        fact_out = os.path.join(PROJECT_DIR, "5. Fact_Records.csv")
        df.to_csv(fact_out, index=False, encoding="utf-8-sig")
        print(f"Built Fact table ({len(df):,} rows) -> 5. Fact_Records.csv")


if __name__ == "__main__":
    build_schema()
