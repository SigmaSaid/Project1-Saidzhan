from pathlib import Path

import numpy as np
import pandas as pd

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None


DATA_URL = "https://jaygupta797.github.io/slides/datasci/plastic.tsv"
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

# Minimum number of products a tag needs to be included in the
# tag-level breakdown / within-tag correlation analysis.
MIN_TAG_SIZE = 15
TOP_N_TAGS_FOR_CORR = 4


df = pd.read_csv(DATA_URL, sep="\t")

keep = df.columns.str.endswith("_ng_serving")
keep &= ~df.columns.str.contains("equivalent")
keep &= ~df.columns.str.contains("percentile")

raw = df.loc[:, keep].astype(str)
raw.columns = raw.columns.str.replace("_ng_serving", "", regex=False)


is_censored = raw.apply(lambda col: col.str.contains("<", na=False))
is_blank = raw.apply(lambda col: col.str.strip().isin(["", "nan", "none", "None"]))
is_missing = is_blank  # truly no value reported at all

# Numeric value extracted regardless of censor status (this is what v1 used
# for everything - kept here as X_asis for comparison / backwards compat).
X_asis = raw.apply(
    lambda col: pd.to_numeric(
        col.str.extract(r"(\d+(?:\.\d+)?)")[0],
        errors="coerce",
    )
)

# Detected-only version: non-detects and missing values become NaN so they
# don't get silently treated as real measured concentrations.
X_detected = X_asis.mask(is_censored | is_missing)

analytes = X_asis.columns


n = len(df)
summary = pd.DataFrame(
    {
        "Analyte": analytes,
        "N_reported": raw.notna().sum().values,
        "Reporting_rate_%": (raw.apply(lambda c: (~is_blank[c.name]).mean() * 100)).round(1).values,
        "N_nondetect": is_censored.sum().values,
        "Nondetect_rate_%": (is_censored.mean() * 100).round(1).values,
        "N_detected": X_detected.count().values,
        "Detection_rate_%": (X_detected.notna().mean() * 100).round(1).values,
        "Mean_detected": X_detected.mean().round(2).values,
        "Median_detected": X_detected.median().round(2).values,
        "Std_detected": X_detected.std().round(2).values,
        "Min_detected": X_detected.min().round(2).values,
        "Max_detected": X_detected.max().round(2).values,
    }
)
summary = summary.sort_values("Detection_rate_%", ascending=False)
summary.to_csv(OUTPUT_DIR / "analyte_summary.csv", index=False)


product_totals = df[["id", "product_id", "product", "tags"]].copy()
product_totals["total_asis"] = X_asis.sum(axis=1, min_count=1)
product_totals["total_detected_only"] = X_detected.sum(axis=1, min_count=1)
product_totals["n_analytes_reported"] = raw.notna().sum(axis=1)
product_totals["n_nondetect"] = is_censored.sum(axis=1)
product_totals["pct_nondetect"] = (
    product_totals["n_nondetect"] / product_totals["n_analytes_reported"].replace(0, np.nan) * 100
).round(1)

product_totals = product_totals.sort_values("total_asis", ascending=False)
product_totals.to_csv(OUTPUT_DIR / "product_totals.csv", index=False)


missing = pd.DataFrame(
    {
        "Analyte": analytes,
        "Missing": is_missing.sum().values,
        "Nondetect": is_censored.sum().values,
        "Detected": X_detected.count().values,
    }
).sort_values("Missing", ascending=False)
missing.to_csv(OUTPUT_DIR / "missing_values.csv", index=False)


correlation = X_detected.corr()
correlation.to_csv(OUTPUT_DIR / "correlation_matrix.csv")


tags_exploded = df["tags"].fillna("").str.split(",").explode().str.strip()
tag_counts = tags_exploded.value_counts().reset_index()
tag_counts.columns = ["Tag", "Count"]
tag_counts.to_csv(OUTPUT_DIR / "tag_counts.csv", index=False)

top_tags = tag_counts[tag_counts["Count"] >= MIN_TAG_SIZE]["Tag"].tolist()

# total_ng_serving by tag: explode product_totals by tag, then summarize.
product_totals_tagged = product_totals.copy()
product_totals_tagged["tag_list"] = df["tags"].fillna("").str.split(",")
product_totals_tagged["tag_list"] = product_totals_tagged["tag_list"].apply(
    lambda lst: [t.strip() for t in lst if t.strip()]
)
exploded = product_totals_tagged.explode("tag_list")
exploded = exploded[exploded["tag_list"].isin(top_tags)]

tag_load_summary = (
    exploded.groupby("tag_list")["total_asis"]
    .agg(["count", "median", "mean", "std"])
    .round(1)
    .sort_values("median", ascending=False)
    .reset_index()
    .rename(columns={"tag_list": "Tag"})
)
tag_load_summary.to_csv(OUTPUT_DIR / "total_load_by_tag.csv", index=False)


corr_diff_rows = []
top_corr_tags = tag_load_summary["Tag"].head(TOP_N_TAGS_FOR_CORR).tolist()

for tag in top_corr_tags:
    idx = df["tags"].fillna("").str.split(",").apply(
        lambda lst: tag in [t.strip() for t in lst]
    )
    sub = X_detected.loc[idx]
    if sub.shape[0] < MIN_TAG_SIZE:
        continue
    sub_corr = sub.corr()
    for i, a1 in enumerate(analytes):
        for a2 in analytes[i + 1:]:
            overall_r = correlation.loc[a1, a2]
            tag_r = sub_corr.loc[a1, a2]
            if pd.isna(overall_r) or pd.isna(tag_r):
                continue
            diff = tag_r - overall_r
            corr_diff_rows.append(
                {
                    "Tag": tag,
                    "Analyte_1": a1,
                    "Analyte_2": a2,
                    "Corr_within_tag": round(tag_r, 2),
                    "Corr_overall": round(overall_r, 2),
                    "Diff": round(diff, 2),
                    "N_in_tag": sub.shape[0],
                }
            )

corr_diff = pd.DataFrame(corr_diff_rows).sort_values(
    "Diff", key=lambda s: s.abs(), ascending=False
)
corr_diff.to_csv(OUTPUT_DIR / "within_tag_vs_overall_correlation.csv", index=False)


if plt is not None:

    # Reporting rate (old "coverage") - kept for reference, but now clearly
    # labeled as reporting rate, not detection rate.
    summary.sort_values("Reporting_rate_%").plot.barh(
        x="Analyte", y="Reporting_rate_%", legend=False, figsize=(8, 6),
    )
    plt.xlabel("Reporting rate (%) - has ANY value, detect or non-detect")
    plt.xlim(0, 100)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "reporting_rate.png", dpi=150)
    plt.close()

    # Detection rate - the more informative version of "coverage": what
    # fraction of products actually had this analyte detected above LOQ.
    summary.sort_values("Detection_rate_%").plot.barh(
        x="Analyte", y="Detection_rate_%", legend=False, figsize=(8, 6), color="darkorange",
    )
    plt.xlabel("Detection rate (%) - actually detected above LOQ")
    plt.xlim(0, 100)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "detection_rate.png", dpi=150)
    plt.close()

    # Boxplots (detected values only, log scale)
    X_detected.plot.box(figsize=(10, 6), logy=True, rot=60)
    plt.ylabel("ng/serving (detected values only)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "boxplots.png", dpi=150)
    plt.close()

    # Histograms (detected values only)
    X_detected.hist(figsize=(12, 8))
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "histograms.png", dpi=150)
    plt.close()

    # Correlation heatmap (detected values only)
    plt.figure(figsize=(8, 8))
    plt.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)
    plt.colorbar()
    plt.xticks(range(len(correlation.columns)), correlation.columns, rotation=90)
    plt.yticks(range(len(correlation.columns)), correlation.columns)
    plt.title("Analyte correlation (detected values only)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "correlation_heatmap.png", dpi=150)
    plt.close()

    # Top products by total (as-is)
    top10 = product_totals.head(10)
    plt.figure(figsize=(9, 5))
    plt.barh(top10["product"], top10["total_asis"])
    plt.xlabel("Total ng/serving (as-is, non-detects at LOQ)")
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "top_products.png", dpi=150)
    plt.close()

    # NEW: total_ng_serving by tag
    box_data = [
        exploded.loc[exploded["tag_list"] == t, "total_asis"].dropna()
        for t in tag_load_summary["Tag"]
    ]
    plt.figure(figsize=(9, 6))
    plt.boxplot(box_data, labels=tag_load_summary["Tag"], vert=False)
    plt.xscale("log")
    plt.xlabel("Total ng/serving (log scale)")
    plt.title(f"Total chemical load by product tag (tags with >= {MIN_TAG_SIZE} products)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "total_load_by_tag.png", dpi=150)
    plt.close()


top_detect = summary.sort_values("Detection_rate_%", ascending=False).iloc[0]
low_detect = summary.sort_values("Detection_rate_%", ascending=True).iloc[0]
top3_median = summary.sort_values("Median_detected", ascending=False).head(3)["Analyte"].tolist()
worst_tag = tag_load_summary.iloc[0]
biggest_gap = corr_diff.iloc[0] if len(corr_diff) else None

report = f"""# PlasticList Exploratory Data Analysis (v2)

## Dataset

- Rows: {len(df):,}
- Unique products: {df["product_id"].nunique():,}
- Analytes: {len(analytes)}

## Detects vs. non-detects

Reporting rate (does a value exist at all) is near 100% for almost every
analyte, which is why the original coverage chart looked flat -- it was
really measuring "was a row filled in", not "was the chemical actually
found". Once "<LOQ" values are separated out, detection rate tells a
different story:

- Highest detection rate: **{top_detect["Analyte"]}** ({top_detect["Detection_rate_%"]}% of products)
- Lowest detection rate: **{low_detect["Analyte"]}** ({low_detect["Detection_rate_%"]}% of products)

See `reporting_rate.png` (old metric, for comparison) vs `detection_rate.png`
(new metric).

## Total load per product

`product_totals.csv` now reports three numbers per product:
- `total_asis`: matches the original approach (non-detects counted at LOQ)
- `total_detected_only`: non-detects excluded
- `n_nondetect` / `pct_nondetect`: how many analytes behind that total were
  actually non-detects, so a reader can judge how much to trust a high
  ranking.

## Highest median concentrations (detected only)

{', '.join(f'**{a}**' for a in top3_median)}

## Total load by product tag

Tag with highest median total load (among tags with >= {MIN_TAG_SIZE}
products): **{worst_tag['Tag']}** (median {worst_tag['median']:,.0f} ng/serving,
n={int(worst_tag['count'])}). Full ranking in `total_load_by_tag.csv` and
`total_load_by_tag.png`.

## Analyte pairs that behave differently within a tag vs. overall

{"Largest divergence: **" + biggest_gap["Analyte_1"] + "** vs **" + biggest_gap["Analyte_2"] + "** within **" + biggest_gap["Tag"] + "** (r=" + str(biggest_gap["Corr_within_tag"]) + " within tag vs r=" + str(biggest_gap["Corr_overall"]) + " overall)." if biggest_gap is not None else "No tag met the minimum sample size for this comparison."}

See `within_tag_vs_overall_correlation.csv` for the full ranked list.

## Generated files

- analyte_summary.csv, missing_values.csv
- product_totals.csv, total_load_by_tag.csv, tag_counts.csv
- correlation_matrix.csv, within_tag_vs_overall_correlation.csv
- reporting_rate.png, detection_rate.png, boxplots.png, histograms.png
- correlation_heatmap.png, top_products.png, total_load_by_tag.png
"""

(OUTPUT_DIR / "REPORT.md").write_text(report, encoding="utf-8")

print(f"Loaded {len(df):,} rows")
print(f"Analyzed {len(analytes)} analytes")
print(f"Results written to {OUTPUT_DIR}/")
