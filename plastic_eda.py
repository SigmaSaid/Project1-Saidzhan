from pathlib import Path

import pandas as pd

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None


DATA_URL = "https://jaygupta797.github.io/slides/datasci/plastic.tsv"
OUTPUT_DIR = Path("outputs")

OUTPUT_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_URL, sep="\t")

keep = df.columns.str.endswith("_ng_serving")
keep &= ~df.columns.str.contains("equivalent")
keep &= ~df.columns.str.contains("percentile")

X = df.loc[:, keep]

X = X.apply(
    lambda col: pd.to_numeric(
        col.astype(str).str.extract(r"(\d+(?:\.\d+)?)")[0],
        errors="coerce",
    )
)

X.columns = X.columns.str.replace("_ng_serving", "", regex=False)

summary = pd.DataFrame(
    {
        "Analyte": X.columns,
        "Count": X.count().values,
        "Missing": X.isna().sum().values,
        "Coverage (%)": (X.notna().mean() * 100).round(1).values,
        "Mean": X.mean().round(2).values,
        "Median": X.median().round(2).values,
        "Std": X.std().round(2).values,
        "Min": X.min().round(2).values,
        "Max": X.max().round(2).values,
    }
)

summary.to_csv(OUTPUT_DIR / "analyte_summary.csv", index=False)

product_totals = df[["id", "product_id", "product"]].copy()
product_totals["total_ng_serving"] = X.sum(axis=1)
product_totals = product_totals.sort_values(
    "total_ng_serving", ascending=False
)

product_totals.to_csv(
    OUTPUT_DIR / "product_totals.csv",
    index=False,
)

missing = pd.DataFrame(
    {
        "Analyte": X.columns,
        "Missing": X.isna().sum().values,
    }
).sort_values("Missing", ascending=False)

missing.to_csv(
    OUTPUT_DIR / "missing_values.csv",
    index=False,
)

correlation = X.corr()
correlation.to_csv(
    OUTPUT_DIR / "correlation_matrix.csv"
)

tag_counts = (
    df["tags"]
    .fillna("")
    .str.split(",")
    .explode()
    .str.strip()
    .value_counts()
    .reset_index()
)

tag_counts.columns = ["Tag", "Count"]
tag_counts.to_csv(
    OUTPUT_DIR / "tag_counts.csv",
    index=False,
)

if plt is not None:

    summary.sort_values("Coverage (%)").plot.barh(
        x="Analyte",
        y="Coverage (%)",
        legend=False,
        figsize=(8, 6),
    )
    plt.xlabel("Coverage (%)")
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "coverage.png",
        dpi=150,
    )
    plt.close()

    X.plot.box(
        figsize=(10, 6),
        logy=True,
        rot=60,
    )
    plt.ylabel("ng/serving")
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "boxplots.png",
        dpi=150,
    )
    plt.close()

    X.hist(figsize=(12, 8))
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "histograms.png",
        dpi=150,
    )
    plt.close()

    plt.figure(figsize=(8, 8))
    plt.imshow(correlation, cmap="coolwarm")
    plt.colorbar()
    plt.xticks(
        range(len(correlation.columns)),
        correlation.columns,
        rotation=90,
    )
    plt.yticks(
        range(len(correlation.columns)),
        correlation.columns,
    )
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "correlation_heatmap.png",
        dpi=150,
    )
    plt.close()

    top10 = product_totals.head(10)

    plt.figure(figsize=(9, 5))
    plt.barh(
        top10["product"],
        top10["total_ng_serving"],
    )
    plt.xlabel("Total ng/serving")
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "top_products.png",
        dpi=150,
    )
    plt.close()

report = f"""# PlasticList Exploratory Data Analysis

## Dataset

- Rows: {len(df):,}
- Unique products: {df["product_id"].nunique():,}
- Analytes: {X.shape[1]}

## Summary

The dataset contains measurements of multiple plastic-related analytes reported in nanograms per serving. Equivalent and percentile columns were excluded, and numeric values were extracted from the reported measurements.

The analyte with the greatest coverage is **{summary.sort_values("Coverage (%)", ascending=False).iloc[0]["Analyte"]}**, appearing in **{summary.sort_values("Coverage (%)", ascending=False).iloc[0]["Coverage (%)"]}%** of products.

The highest median concentrations are reported for **{summary.sort_values("Median", ascending=False).iloc[0]["Analyte"]}**, **{summary.sort_values("Median", ascending=False).iloc[1]["Analyte"]}**, and **{summary.sort_values("Median", ascending=False).iloc[2]["Analyte"]}**.

The largest maximum values are reported for **{summary.sort_values("Max", ascending=False).iloc[0]["Analyte"]}**, **{summary.sort_values("Max", ascending=False).iloc[1]["Analyte"]}**, and **{summary.sort_values("Max", ascending=False).iloc[2]["Analyte"]}**.

## Generated Files

- analyte_summary.csv
- product_totals.csv
- missing_values.csv
- correlation_matrix.csv
- tag_counts.csv
- coverage.png
- boxplots.png
- histograms.png
- correlation_heatmap.png
- top_products.png
"""

(OUTPUT_DIR / "REPORT.md").write_text(report, encoding="utf-8")

print(f"Loaded {len(df):,} rows")
print(f"Analyzed {X.shape[1]} analytes")
print(f"Results written to {OUTPUT_DIR}/")
