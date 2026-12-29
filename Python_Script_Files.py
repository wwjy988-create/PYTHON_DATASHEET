
import math
import statistics
import numpy as np
import pandas as pd
import scipy.stats
import matplotlib
matplotlib.use("module://matplotlib_inline.backend_inline")   # show charts in the Spyder Plots pane
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

plt.style.use("ggplot")
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 10)
pd.set_option("display.float_format", lambda v: f"{v:,.2f}")


df = pd.read_csv(r"E:\insurance_project\complaints_by_file_company.csv", parse_dates=["opened_date", "closed_date"])
df = df[(df["opened_date"] >= "2022-01-01") & (df["opened_date"] <= "2026-11-30")]
closed = df[df["status"] == "Closed"].copy()
REASONS = ["Claim Handling", "PolicyHolder Service", "Underwriting", "Marketing & Sales"]
single = closed[closed["reasons"].isin(REASONS)].copy()
print("Closed complaints:", len(closed), "| single-reason complaints:", len(single))



def describe_variable(values, name):
    """Print central tendency, variability and shape for one variable."""
    x = pd.Series(values).dropna()
    q1, q3 = x.quantile([0.25, 0.75])
    result = {"n": len(x), "mean": statistics.fmean(x), "median": statistics.median(x),
              "mode": statistics.multimode(x)[:3], "std dev": np.std(x, ddof=1),
              "skewness": scipy.stats.skew(x, bias=False), "IQR": q3 - q1, "max": np.max(x)}
    print(f"\n--- {name} ---")
    for key, val in result.items():
        print(f"{key:>9}: {val if isinstance(val, list) else round(val, 2)}")
    return result


stats_days = describe_variable(closed["days_to_close"], "Resolution time (days)")
stats_paid = describe_variable(closed.loc[closed["recovery_usd"] > 0, "recovery_usd"], "Recovery > 0 (USD)")
print("Share of complaints with a recovery:", round((closed["recovery_usd"] > 0).mean(), 4))


rows = []
for reason in REASONS:
    sub = single[single["reasons"] == reason]
    n = len(sub)
    rate = (sub["recovery_usd"] > 0).mean()
    rows.append({"reason": reason, "complaints": n,
                 "recovery_rate_%": 100 * rate,
                 "se_%": 100 * math.sqrt(rate * (1 - rate) / n),
                 "cost_per_complaint": sub["recovery_usd"].sum() / n,
                 "total_recovery": sub["recovery_usd"].sum()})
by_reason = pd.DataFrame(rows).set_index("reason")
by_reason["share_of_recovery_%"] = 100 * by_reason["total_recovery"] / by_reason["total_recovery"].sum()
print("\n", by_reason)

for reason, r in by_reason.iterrows():
    if r["share_of_recovery_%"] >= 50:
        label = "PRIORITY"
    elif r["recovery_rate_%"] >= 10:
        label = "WATCH"
    else:
        label = "LOW"
    print(f"{reason:<22} {label}")

closed["coverage"] = closed["coverages"].fillna("Not recorded").str.split("; ").str[0]
by_cov = closed.groupby("coverage").agg(complaints=("file_no", "size"),
                                        total_recovery=("recovery_usd", "sum"))
by_cov["cost_per_complaint"] = by_cov["total_recovery"] / by_cov["complaints"]
top_cov = by_cov.sort_values("total_recovery", ascending=False).head(10)
print("\n", top_cov)


r1, p1 = scipy.stats.pearsonr(closed["days_to_close"], closed["recovery_usd"])
print(f"\nDays vs recovery: r = {r1:.4f}, r^2 = {r1**2:.4f}, p = {p1:.3g}")


company = (closed.groupby("company")
                 .agg(complaints=("file_no", "size"),
                      total_recovery=("recovery_usd", "sum"),
                      median_days=("days_to_close", "median"),
                      claim_share=("reasons", lambda s: (s == "Claim Handling").mean()))
                 .query("complaints >= 20"))
X1, y = company[["complaints"]].to_numpy(), company["total_recovery"].to_numpy()
model1 = LinearRegression().fit(X1, y)
X2 = company[["complaints", "median_days", "claim_share"]].to_numpy()
model2 = LinearRegression().fit(X2, y)
print(f"\nCompanies: {len(company)}")
print(f"Simple:   R2 = {model1.score(X1, y):.4f}, intercept = {model1.intercept_:,.2f}, slope = {model1.coef_[0]:,.2f}")
print(f"Multiple: R2 = {model2.score(X2, y):.4f}, coefficients = {np.round(model2.coef_, 2)}")
print(f"Predicted recovery for 500 complaints: {model1.predict(np.array([[500]]))[0]:,.2f}")

lin = scipy.stats.linregress(company["complaints"], company["total_recovery"])
rest = company.drop(index=company["complaints"].idxmax())
lin2 = scipy.stats.linregress(rest["complaints"], rest["total_recovery"])
print(f"Without largest insurer: slope = {lin2.slope:,.2f}, r = {lin2.rvalue:.4f}, R2 = {lin2.rvalue**2:.4f}")


claim = by_reason.loc["Claim Handling"]
avoided = 0.10 * claim["complaints"]
saving = avoided * claim["cost_per_complaint"]
years = (pd.Timestamp("2026-11-30") - pd.Timestamp("2022-01-01")).days / 365.25
print(f"\nScenario: {avoided:,.0f} fewer complaints -> US${saving:,.0f} "
      f"over {years:.1f} years (US${saving / years:,.0f} per year)")

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.bar(by_reason.index, by_reason["recovery_rate_%"], yerr=1.96 * by_reason["se_%"],
       capsize=6, color=["firebrick", "darkorange", "steelblue", "grey"])
ax.set_ylabel("Complaints with a recovery (%)")
ax.set_title("Figure 1. Recovery rate by complaint reason (95% CI)")
fig.savefig(r"E:\insurance_project\fig1_recovery_rate.png", dpi=150, bbox_inches="tight")

fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(top_cov.index[::-1], top_cov["total_recovery"][::-1] / 1e6, color="teal")
ax.set_xlabel("Total recovery (USD million)")
ax.set_title("Figure 2. Top 10 coverage lines by consumer recovery")
fig.savefig(r"E:\insurance_project\fig2_coverage_recovery.png", dpi=150, bbox_inches="tight")

fig, ax = plt.subplots(figsize=(8, 5))
order = np.sort(company["complaints"].to_numpy())
line = f"y = {lin.intercept:,.0f} + {lin.slope:,.1f}x, r = {lin.rvalue:.2f}"
ax.plot(company["complaints"], company["total_recovery"] / 1e6, linewidth=0, marker="s", label="Insurers")
ax.plot(order, (lin.intercept + lin.slope * order) / 1e6, color="black", label=line)
ax.set_xlabel("Closed complaints per insurer")
ax.set_ylabel("Total recovery (USD million)")
ax.set_title("Figure 3. Complaint volume vs total recovery by insurer")
ax.legend(facecolor="white")
fig.savefig(r"E:\insurance_project\fig3_volume_regression.png", dpi=150, bbox_inches="tight")


yearly = df.groupby(df["opened_date"].dt.year).agg(complaints=("file_no", "size"))
yearly["change_%"] = yearly["complaints"].pct_change() * 100
print("\nComplaints opened per year (2026 = Jan-Nov only):\n", yearly)

full = yearly.loc[2022:2025]
trend = scipy.stats.linregress(full.index, full["complaints"])
print(f"Trend 2022-2025: {trend.slope:,.0f} more complaints per year, r = {trend.rvalue:.3f}")
print(f"2026 annualised (x 12/11): {yearly.loc[2026, 'complaints'] * 12 / 11:,.0f}")

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(full.index, full["complaints"], color="navy", marker="o", label="Complaints opened (full year)")
ax.plot([2025, 2026], yearly.loc[2025:2026, "complaints"], color="navy", marker="o",
        linestyle=":", label="2026 (Jan-Nov only)")
ax.plot(full.index, trend.intercept + trend.slope * full.index, color="red", linestyle="--",
        label=f"Linear trend 2022-2025: +{trend.slope:,.0f} per year")
for year, n in yearly["complaints"].items():
    ax.text(year, n + 180, f"{n:,}", ha="center")
ax.set_xticks(yearly.index)
ax.set_ylim(0, yearly["complaints"].max() * 1.15)
ax.set_xlabel("Year complaint opened")
ax.set_ylabel("Number of complaints")
ax.set_title("Figure 4. Complaints opened per year, 2022-2026")
ax.legend(facecolor="white", loc="lower right")
fig.savefig(r"E:\insurance_project\fig4_yearly_complaints.png", dpi=150, bbox_inches="tight")


top5 = df.nlargest(5, "recovery_usd")[["file_no", "company", "opened_date", "status",
                                       "coverages", "reasons", "sub_reasons", "recovery_usd"]]
print("\nFive largest recoveries, Jan 2022 - Nov 2026:")
print(top5.to_string(index=False))
print(f"Top 5 total: US${top5['recovery_usd'].sum():,.2f} "
      f"({100 * top5['recovery_usd'].sum() / df['recovery_usd'].sum():.1f}% of all recoveries)")


plt.show()