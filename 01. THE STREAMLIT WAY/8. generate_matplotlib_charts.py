import os
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
CLEAN_CSV = os.path.join(PROJECT_DIR, "3. Cleaned_Mobile_Sales.csv")
CHARTS_DIR = os.path.join(PROJECT_DIR, "charts")


def generate_charts():
    os.makedirs(CHARTS_DIR, exist_ok=True)
    df = pd.read_csv(CLEAN_CSV)
    cat_cols = [c for c in df.select_dtypes(include="object").columns if 2 <= df[c].nunique() <= 20]
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    saved = []
    for idx, col in enumerate(cat_cols[:3], 1):
        vc = df[col].value_counts().head(10)
        fig, ax = plt.subplots(figsize=(8, 4.5))
        vc.sort_values().plot(kind="barh", ax=ax, color="#0284c7")
        ax.set_title(f"Top {col} Distribution")
        ax.set_xlabel("Count")
        plt.tight_layout()
        out = os.path.join(CHARTS_DIR, f"chart_cat_{idx}.png")
        fig.savefig(out, dpi=140)
        plt.close(fig)
        saved.append(out)

    for idx, col in enumerate(num_cols[:3], 1):
        s = df[col].dropna()
        if not len(s):
            continue
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.hist(s, bins=20, color="#0d9488", edgecolor="white")
        ax.set_title(f"{col} Distribution")
        ax.set_xlabel(col)
        ax.set_ylabel("Frequency")
        plt.tight_layout()
        out = os.path.join(CHARTS_DIR, f"chart_num_{idx}.png")
        fig.savefig(out, dpi=140)
        plt.close(fig)
        saved.append(out)

    print(f"Generated {len(saved)} PNG charts in charts/")


if __name__ == "__main__":
    generate_charts()
