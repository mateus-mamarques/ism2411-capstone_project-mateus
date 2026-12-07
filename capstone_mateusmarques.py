"""
ISM2411 Capstone — Finance Dataset Analysis
Mateus Marques
12/6/2026

Business Questions:
  1. How does the default rate change as credit scores fall?
  2. Which industries make the bank money, and which lose it?
  3. Do riskier borrowers pay enough extra interest to cover the losses?

AI Disclosure: I used chatGPT to help me organize my repos and for understanding the graphs used for answering the questions.
"""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ── 1. LOAD ───────────────────────────────────────────────────
DATA_FILE = "data/capstone_finance.csv"
df = pd.read_csv
print("Raw shape:", df.shape)
print("\nFirst five rows:")
print(df.head())
print("\nColumn information:")
df.info()
print("\nMissing values:")
print(df.isnull().sum())
print("\nDescriptive summary of raw data:")
print(df.describe(include="all"))

# ── 2. CLEAN ──────────────────────────────────────────────────
# Make the column names simpler and easier to work with.
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_", regex=False)

# Convert the dates into a consistent format. If a date is incorrect, mark it as missing so we can deal with it later.
df["application_date"] = pd.to_datetime(
    df["application_date"], format="mixed", errors="coerce"
)

# Remove rows that have missing or incorrect dates because we need a valid date to include them in the time-based analysis.
df = df.dropna(subset=["application_date"])

# Remove dollar signs and commas from the currency columns so Python can treat them as normal numbers and calculate them.
for column in ["loan_amount", "profit"]:
    df[column] = pd.to_numeric(
        df[column]
        .astype("string")
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip(),
        errors="coerce",
    )

# Remove rows with missing loan amounts because we need this information to compare loan sizes and profits.
df = df.dropna(subset=["loan_amount"])

# Remove any loans with negative amounts because loan values should not be below zero. There are none in this dataset.
df = df[df["loan_amount"] >= 0]

# Keep negative profit values because they show actual losses. Removing them would make the bank's results look better than they really are.

# Convert numeric columns explicitly so later calculations use numeric types.
for column in ["interest_rate", "term_months", "credit_score", "employees"]:
    df[column] = pd.to_numeric(df[column], errors="coerce")

# Mark the credit scores that were missing before filling them in. This lets us keep all the data while avoiding inaccurate results when comparing borrowers by credit score.
df["credit_score_was_missing"] = df["credit_score"].isna()

# Replace the impossible 9,999 employee placeholder with missing, then use the median employee count. The median is less affected by unusually large values.
df.loc[df["employees"] == 9999, "employees"] = pd.NA
df["employees"] = df["employees"].fillna(df["employees"].median())

# Fill in missing credit scores using the median so we don't lose those rows. However, Questions 1 and 3 will not use these values because we don't know the borrowers' actual credit scores.
df["credit_score"] = df["credit_score"].fillna(df["credit_score"].median())

# Standardize industry labels and correct the misspellings identified during inspection. This ensures that one industry is not split across text variants.
df["industry"] = df["industry"].astype("string").str.strip().str.title()
df["industry"] = df["industry"].replace(
    {
        "Resturants": "Restaurants",
        "Constrction": "Construction",
    }
)

# Use "Unknown" for loans with missing regions instead of deleting them, since the rest of the loan information can still be useful.
df["region"] = df["region"].astype("string").str.strip().fillna("Unknown")

# Standardize loan status text so category comparisons use consistent labels.
df["loan_status"] = df["loan_status"].astype("string").str.strip().str.title()

# Remove exact duplicate records so repeated copies do not double-count loans.
df = df.drop_duplicates()

# The repeated Loan IDs have identical information, so remove the duplicate rows and check that each Loan ID only appears once.
if df["loan_id"].duplicated().any():
    raise ValueError("Duplicate Loan ID values remain after duplicate removal.")

print("\nClean shape:", df.shape)
print("\nMissing values after cleaning:")
print(df.isnull().sum())
print("\nIndustry categories after standardization:")
print(sorted(df["industry"].dropna().unique().tolist()))
print("\nLoan status categories:")
print(df["loan_status"].value_counts())

# ── 3. DERIVED COLUMNS ────────────────────────────────────────
df["year"] = df["application_date"].dt.year
df["month"] = df["application_date"].dt.month
df["quarter"] = df["application_date"].dt.quarter
credit_bins = [0, 599, 649, 699, 749, 1000]
credit_labels = ["≤599", "600–649", "650–699", "700–749", "750+"]
df["credit_score_band"] = pd.cut(
    df["credit_score"],
    bins=credit_bins,
    labels=credit_labels,
    include_lowest=True,
    ordered=True,
)

# ── 4. DESCRIPTIVE SUMMARY ────────────────────────────────────
print("\nDescriptive stats (clean):")
print(df.describe())
print("\nLoan amount by region:")
print(df.groupby("region")["loan_amount"].sum().sort_values(ascending=False))
print("\nProfit by loan status:")
print(df.groupby("loan_status")["profit"].agg(["count", "sum", "mean"]))

# Use only records with an originally observed credit score for credit-risk
# comparisons. Median-imputed scores are not evidence of a borrower's true risk.
scored_df = df.loc[~df["credit_score_was_missing"]].copy()

# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# Question: How does the default rate change as credit scores fall?
# "Resolved" means the loan status is Default or Paid Off. Current and Late
# loans are excluded because the dataset does not show their final outcomes.
resolved_df = scored_df[
    scored_df["loan_status"].isin(["Default", "Paid Off"])
].copy()

default_summary = (
    resolved_df.groupby("credit_score_band", observed=False)
    .agg(
        resolved_loans=("loan_id", "count"),
        defaults=("loan_status", lambda values: (values == "Default").sum()),
    )
    .reset_index()
)
default_summary["default_rate"] = (
    default_summary["defaults"] / default_summary["resolved_loans"] * 100
)

fig, ax = plt.subplots(figsize=(9, 5.5))
bars = ax.bar(
    default_summary["credit_score_band"].astype(str),
    default_summary["default_rate"],
    color=[
        "#9B3D3D" if value >= 50 else "#C47A42" if value >= 30 else "#4F8068"
        for value in default_summary["default_rate"]
    ],
)
ax.set_title("Default Rate by Borrower Credit Score", fontsize=15, weight="bold")
ax.set_xlabel("Credit Score Range")
ax.set_ylabel("Default Rate (%)")
ax.set_ylim(0, max(default_summary["default_rate"].max() * 1.2, 10))
ax.grid(axis="y", alpha=0.25)
for bar, rate, count in zip(
    bars, default_summary["default_rate"], default_summary["resolved_loans"]
):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 1,
        f"{rate:.1f}%\n(n={count})",
        ha="center",
        va="bottom",
        fontsize=9,
    )
fig.text(
    0.5, 0.01,
    "Resolved loans only (Default or Paid Off); Current and Late loans and "
    "originally missing credit scores are excluded.",
    ha="center", fontsize=8, color="#555555",
)
fig.tight_layout(rect=[0, 0.06, 1, 1])
fig.savefig(CHARTS_DIR / "question1_default_rate.png", dpi=200, bbox_inches="tight")
plt.close(fig)

print("\nBUSINESS QUESTION 1: Default rate by credit score")
print(default_summary.to_string(index=False, formatters={"default_rate": "{:.1f}%".format}))
# Compares the default rates of borrowers with the lowest and highest credit scores.
nonempty_q1 = default_summary[default_summary["resolved_loans"] > 0]
if len(nonempty_q1) >= 2:
    lowest_q1 = nonempty_q1.iloc[0]
    highest_q1 = nonempty_q1.iloc[-1]
    print(
        f"Finding: The {lowest_q1['credit_score_band']} group had a "
        f"{lowest_q1['default_rate']:.1f}% default rate, compared with "
        f"{highest_q1['default_rate']:.1f}% for the {highest_q1['credit_score_band']} group."
    )

# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Question: Which industries make the bank money, and which lose it?
# Total recorded profit is summed by industry. Negative totals are kept because
# they represent financial losses and are central to this question.
industry_summary = (
    df.groupby("industry")
    .agg(
        loans=("loan_id", "count"),
        total_profit=("profit", "sum"),
        average_profit=("profit", "mean"),
        total_loan_amount=("loan_amount", "sum"),
    )
    .reset_index()
)
industry_summary["profit_margin_pct"] = (
    industry_summary["total_profit"] / industry_summary["total_loan_amount"] * 100
)
industry_summary = industry_summary.sort_values("total_profit", ascending=True)

fig, ax = plt.subplots(figsize=(10, 6))
bar_colors = [
    "#C61BD9" if value >= 0 else "#42D72E"
    for value in industry_summary["total_profit"]
]
bars = ax.barh(industry_summary["industry"], industry_summary["total_profit"], color=bar_colors)
ax.axvline(0, color="#382095", linewidth=0.9)
ax.set_title("Total Recorded Profit by Industry", fontsize=15, weight="bold")
ax.set_xlabel("Total Profit / Loss ($)")
ax.set_ylabel("Industry")
ax.grid(axis="x", alpha=0.25)
max_abs = max(abs(industry_summary["total_profit"]).max(), 1)
ax.set_xlim(-max_abs * 1.28, max_abs * 1.28)
for bar, value in zip(bars, industry_summary["total_profit"]):
    offset = max_abs * 0.015
    ax.text(
        value + (offset if value >= 0 else -offset),
        bar.get_y() + bar.get_height() / 2,
        f"${value:,.0f}",
        ha="left" if value >= 0 else "right",
        va="center",
        fontsize=8,
    )
fig.tight_layout()
fig.savefig(CHARTS_DIR / "question2_industry_profit.png", dpi=200, bbox_inches="tight")
plt.close(fig)

print("\nBUSINESS QUESTION 2: Total recorded profit by industry")
print(
    industry_summary.sort_values("total_profit", ascending=False)
    [["industry", "loans", "total_profit", "average_profit", "profit_margin_pct"]]
    .to_string(index=False, formatters={
        "total_profit": "${:,.2f}".format,
        "average_profit": "${:,.2f}".format,
        "profit_margin_pct": "{:.2f}%".format,
    })
)
# Find which industry makes the most money and which one loses the most.
best_industry = industry_summary.loc[industry_summary["total_profit"].idxmax()]
worst_industry = industry_summary.loc[industry_summary["total_profit"].idxmin()]
print(
    f"Finding: {best_industry['industry']} had the highest total recorded profit "
    f"(${best_industry['total_profit']:,.2f}), while {worst_industry['industry']} "
    f"had the largest recorded loss (${worst_industry['total_profit']:,.2f})."
)

# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# Question: Do riskier borrowers pay enough extra interest to cover the losses?
# Compare the interest rates and profits for each credit score group. This helps us see if higher interest rates are enough to cover the losses.
risk_pricing_summary = (
    scored_df.groupby("credit_score_band", observed=False)
    .agg(
        loans=("loan_id", "count"),
        average_interest_rate=("interest_rate", "mean"),
        total_profit=("profit", "sum"),
        total_loan_amount=("loan_amount", "sum"),
    )
    .reset_index()
)
risk_pricing_summary["profit_margin_pct"] = (
    risk_pricing_summary["total_profit"]
    / risk_pricing_summary["total_loan_amount"] * 100
)

fig, axes = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
x_labels = risk_pricing_summary["credit_score_band"].astype(str)
rate_bars = axes[0].bar(x_labels, risk_pricing_summary["average_interest_rate"], color="#527A9B")
axes[0].set_title("Average Interest Rate by Credit Score", fontsize=12, weight="bold")
axes[0].set_ylabel("Average Interest Rate (%)")
axes[0].grid(axis="y", alpha=0.25)
for bar, value in zip(rate_bars, risk_pricing_summary["average_interest_rate"]):
    axes[0].text(
        bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.2,
        f"{value:.2f}%", ha="center", va="bottom", fontsize=9
    )

margin_values = risk_pricing_summary["profit_margin_pct"]
margin_bars = axes[1].bar(
    x_labels,
    margin_values,
    color=["#A64B4B" if value < 0 else "#4F8068" for value in margin_values],
)
axes[1].axhline(0, color="#333333", linewidth=0.9)
axes[1].set_title("Recorded Profit Margin by Credit Score", fontsize=12, weight="bold")
axes[1].set_ylabel("Profit Margin (%)")
axes[1].set_xlabel("Credit Score Range")
axes[1].grid(axis="y", alpha=0.25)
for bar, value in zip(margin_bars, margin_values):
    vertical_offset = 0.12 if value >= 0 else -0.12
    axes[1].text(
        bar.get_x() + bar.get_width() / 2,
        value + vertical_offset,
        f"{value:.2f}%",
        ha="center",
        va="bottom" if value >= 0 else "top",
        fontsize=9,
    )
fig.suptitle(
    "Interest Rates and Recorded Profitability Across Credit Risk Groups",
    fontsize=14, weight="bold", y=0.99
)
fig.text(
    0.5, 0.01,
    "Profit margin = total recorded profit ÷ total loan amount. "
    "Originally missing credit scores are excluded. This is not a direct measure "
    "of interest income collected.",
    ha="center", fontsize=8, color="#555555",
)
fig.tight_layout(rect=[0, 0.06, 1, 0.96])
fig.savefig(CHARTS_DIR / "question3_risk_pricing.png", dpi=200, bbox_inches="tight")
plt.close(fig)

print("\nBUSINESS QUESTION 3: Interest rates and recorded profitability by credit score")
print(
    risk_pricing_summary[
        ["credit_score_band", "loans", "average_interest_rate", "profit_margin_pct"]
    ].to_string(index=False, formatters={
        "average_interest_rate": "{:.2f}%".format,
        "profit_margin_pct": "{:.2f}%".format,
    })
)
# Compare borrowers with the lowest and highest credit scores. Check if the higher interest rates for riskier borrowers lead to better profits.
lowest_risk_group = risk_pricing_summary.iloc[0]
highest_risk_group = risk_pricing_summary.iloc[-1]
print(
    f"Finding: The lowest-score group paid an average rate of "
    f"{lowest_risk_group['average_interest_rate']:.2f}% and had a recorded "
    f"profit margin of {lowest_risk_group['profit_margin_pct']:.2f}%. "
    f"The highest-score group paid {highest_risk_group['average_interest_rate']:.2f}% "
    f"and had a {highest_risk_group['profit_margin_pct']:.2f}% margin."
)

# ── 8. SAVE CLEAN DATA ────────────────────────────────────────
df.to_csv(CLEAN_FILE, index=False)
print(f"\nClean data saved to: {CLEAN_FILE}")
print(f"Charts saved to: {CHARTS_DIR}")
print("Capstone analysis complete.")
