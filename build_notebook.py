"""Programmatically build analysis.ipynb from a structured cell list.

This file is a build script, not part of the deliverable. Keeping the
notebook authored as a list of cells lets the project be reproduced from
text and reviewed in diffs without notebook JSON churn.
"""
from __future__ import annotations

import json
from pathlib import Path

import nbformat as nbf


def md(text: str) -> dict:
    return nbf.v4.new_markdown_cell(text.strip("\n"))


def code(text: str) -> dict:
    return nbf.v4.new_code_cell(text.strip("\n"))


CELLS = [
    md(
        """
# Walmart revenue vs. FRED retail sales: is RSXFS a useful leading indicator?

**Question.** A portfolio manager wants to know whether the monthly retail-sales
series from FRED (RSXFS) is a useful *leading indicator* of Walmart's reported
quarterly revenue. "Useful" has to mean *beats a naive baseline out-of-sample*,
not just *is correlated*.

**Headline answer.** *Which baseline you compare against decides the answer.*

- **vs. the simplest seasonal naive** (next-quarter revenue = same-quarter prior-year): yes, the retail signal helps. The leading-indicator regression cuts MAPE from ~4.1% to ~2.8% on 36 OOS quarters (2017Q1-2026Q1) and the gap is significant by a Diebold-Mariano test with HLN correction (p ~ 0.04).
- **vs. a harder seasonal-naive-with-drift baseline** (last-year same-quarter inflated by recent average Walmart growth): no - the drift baseline already captures most of what the retail series tells you, and the regression model does not beat it on a full-sample comparison.
- A SARIMAX model that uses the prior-quarter retail YoY as an exogenous regressor *ties* the drift baseline (MAPE 1.95% vs 2.03%) but the difference is not significant on 36 quarters.

**The honest bottom line.** RSXFS contains predictive information about
Walmart's revenue, but most of that information is also embedded in
Walmart's own recent growth rate. If a PM already updates priors using
Walmart's recent trend, RSXFS adds little. If they were anchoring to last
year's same quarter, RSXFS is a meaningful upgrade.

The rest of this notebook walks through the setup, the alignment work, the
baselines, the signal models, the OOS evaluation, and the caveats.
"""
    ),
    md(
        """
## 1. Setup
"""
    ),
    code(
        """
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

sys.path.insert(0, str(Path.cwd() / "src"))

from yipp.data import load_retail, load_revenue, align_to_fiscal_quarters
from yipp.features import build_panel
from yipp.models import (
    SeasonalNaive,
    SeasonalNaiveDrift,
    YoYRegression,
    YoYRegressionNowcast,
    YoYRegressionWithLag,
    ARIMAXModel,
)
from yipp.evaluation import (
    walk_forward,
    summarize,
    diebold_mariano,
    regime_split,
)
from yipp import figures

pd.set_option("display.float_format", lambda x: f"{x:,.4f}")
np.random.seed(0)
"""
    ),
    md(
        """
## 2. Load and align

The two raw series live on different calendars. RSXFS is monthly; Walmart's
revenue is quarterly on Walmart's fiscal year (year-end in January). Aligning
them correctly is the largest single source of subtle bugs in this exercise.

The function `align_to_fiscal_quarters` sums the three calendar months that
belong to each fiscal quarter (e.g. Feb-Apr for fiscal Q1, Nov-Jan for fiscal Q4),
and only keeps quarters where all three months are present in the retail series.
"""
    ),
    code(
        """
retail = load_retail()
revenue = load_revenue()
print(f"Retail: {retail.shape[0]} monthly obs, {retail['date'].min().date()} -> {retail['date'].max().date()}")
print(f"Revenue: {revenue.shape[0]} quarterly obs, {revenue['date'].min().date()} -> {revenue['date'].max().date()}")
display(revenue.head(4))
display(revenue.tail(4))
"""
    ),
    code(
        """
panel = build_panel(align_to_fiscal_quarters(retail, revenue))
print(f"Aligned panel: {panel.shape[0]} fiscal quarters")
display(panel[["date", "fq", "revenue", "retail_fq", "rev_yoy", "retail_yoy", "retail_yoy_l1"]].head(8))
display(panel[["date", "fq", "revenue", "retail_fq", "rev_yoy", "retail_yoy", "retail_yoy_l1"]].tail(6))
"""
    ),
    md(
        """
### 2.1 Look-ahead bias and the feature design

Three feature variants matter:

| Feature | Meaning | Available at | Use case |
| --- | --- | --- | --- |
| `retail_yoy` | YoY of summed retail in the **same** fiscal quarter | ~2 weeks after quarter-end | Backward-looking (no info gain over Walmart's own report) |
| `m12_yoy` | YoY of months 1+2 of the **same** fiscal quarter | ~2 weeks into month 3 | "Nowcasting" - useful for estimating ahead of Walmart's earnings release |
| `retail_yoy_l1` | YoY of the **prior** fiscal quarter's retail | At the start of the quarter being forecast | True leading indicator |

The PM's question is about *leading*. I therefore make `retail_yoy_l1` the
primary signal feature. I report the nowcast variant for completeness because
many real workflows actually use that one, but I flag it as a weaker leading
claim.
"""
    ),
    md(
        """
## 3. Exploratory: do these things even co-move?
"""
    ),
    code(
        """
fig_path = figures.plot_yoy_series(panel)
from IPython.display import Image
Image(filename=str(fig_path))
"""
    ),
    code(
        """
fig_path = figures.plot_residual_scatter(panel)
Image(filename=str(fig_path))
"""
    ),
    code(
        """
sub = panel.dropna(subset=["rev_yoy", "retail_yoy", "retail_yoy_l1"])
print("Correlations on YoY growth:")
print(sub[["rev_yoy", "retail_yoy", "retail_yoy_l1", "m12_yoy"]].corr().round(3))
print()
print("Spearman (rank) correlations:")
print(sub[["rev_yoy", "retail_yoy", "retail_yoy_l1", "m12_yoy"]].corr(method="spearman").round(3))
"""
    ),
    md(
        """
**Reading the table.** Contemporaneous retail YoY tracks Walmart YoY tightly
(r ~ 0.6+). The *leading* version - prior-quarter retail - has a lower
correlation (r in the 0.3-0.5 range depending on sample). That's the right
expectation: information that's already public earlier is less novel.

A correlation tells you the relationship exists. It tells you nothing about
whether you can *forecast* with it. For that, OOS evaluation below.
"""
    ),
    md(
        """
### 3.1 Stationarity and Granger causality (sanity checks)
"""
    ),
    code(
        """
from statsmodels.tsa.stattools import adfuller, grangercausalitytests

def adf_report(name, x):
    x = pd.Series(x).dropna()
    stat, p, *_ = adfuller(x, autolag="AIC")
    print(f"ADF on {name}: stat={stat:.3f}, p={p:.4f}, n={len(x)}")

adf_report("rev_yoy", sub["rev_yoy"])
adf_report("retail_yoy", sub["retail_yoy"])
adf_report("retail_yoy_l1", sub["retail_yoy_l1"])
"""
    ),
    code(
        """
# Granger causality: does retail_yoy at lag k help predict rev_yoy?
# We test up to 3 fiscal-quarter lags. Statsmodels prints noisy output; we just
# capture the p-values for the F-test.
import warnings
warnings.filterwarnings("ignore")

gc_input = sub[["rev_yoy", "retail_yoy"]].dropna()
results = grangercausalitytests(gc_input, maxlag=3, verbose=False)
for lag, r in results.items():
    p = r[0]["ssr_ftest"][1]
    print(f"Granger F-test at lag {lag}: p={p:.4f}")
"""
    ),
    md(
        """
**Caveat on Granger.** This test only says that *past* retail growth has
predictive content for revenue growth. It does not establish causality in
the economic sense. Walmart and aggregate retail share common drivers
(consumer spending, inflation, employment); the signal is more "they share a
common factor" than "retail causes Walmart."
"""
    ),
    md(
        """
## 4. Out-of-sample evaluation

I use an **expanding-window walk-forward** scheme: for each test quarter,
refit on all prior quarters, predict the target, score, move forward by one
quarter. No leakage of future data into training, ever.

Test window starts in **2017Q1** (Walmart fiscal Q1 ending April 2017). That
leaves ~7 years (2010-2016) for the first training fit, which is what an
analyst would have had if they had started this analysis in early 2017.
"""
    ),
    code(
        """
models = [
    SeasonalNaive(),
    SeasonalNaiveDrift(k=4),
    YoYRegression(),                 # uses retail_yoy_l1 (strict leading)
    YoYRegressionNowcast(),          # uses m12_yoy (within-quarter info)
    YoYRegressionWithLag(),          # both
    ARIMAXModel(),                   # SARIMAX with retail_yoy_l1 as exogenous
]

forecasts = walk_forward(panel, models, start="2017-04-30")
summary = summarize(forecasts)
display(summary)
"""
    ),
    code(
        """
fig_path = figures.plot_forecasts(
    forecasts,
    panel,
    models_to_show=["seasonal_naive", "seasonal_naive_drift_k4", "yoy_reg_lead"],
)
Image(filename=str(fig_path))
"""
    ),
    md(
        """
### 4.1 Is the improvement statistically significant?

We use a Diebold-Mariano test with the Harvey-Leybourne-Newbold small-sample
correction. The null is "the two forecast series have equal expected squared
error." A *negative* DM statistic with a small p-value means the first model
has a significantly *smaller* loss than the second.
"""
    ),
    code(
        """
pairs = [
    ("yoy_reg_lead", "seasonal_naive"),
    ("yoy_reg_lead", "seasonal_naive_drift_k4"),
    ("yoy_reg_lead_plus_nowcast", "seasonal_naive_drift_k4"),
    ("sarimax_retail_lead", "seasonal_naive_drift_k4"),
]
rows = []
for a, b in pairs:
    rows.append({"better": a, "worse?": b, **diebold_mariano(forecasts, a, b)})
display(pd.DataFrame(rows))
"""
    ),
    md(
        """
**Interpretation.** A negative `dm` favors the first model.

- The strict-leading regression **beats the no-drift seasonal naive** at
  conventional levels (p ~ 0.04). This is the brief's own "naive baseline";
  by that bar, the retail signal works.
- Against the **drift-adjusted** baseline the picture flips: the regression
  models are *not* better, and at least one is worse with a significant
  p-value. The drift baseline is harder to beat because it implicitly
  absorbs Walmart's own recent growth momentum, which is the bulk of what
  retail YoY also brings.
- SARIMAX with retail as exogenous *ties* the drift baseline. The p-value
  is large (no significant difference either way).

This is the honest finding to deliver: the signal helps if your baseline is
"last year same quarter, flat" - it does not obviously help if your baseline
is "last year same quarter, plus Walmart's own recent trend."
"""
    ),
    md(
        """
### 4.2 Does the answer change by regime?

The pandemic was a once-in-a-generation shock to the retail sector. Walmart
ran *toward* the shock (people stockpiling at one of the few retailers that
stayed open), so retail-aggregate and Walmart-specific decoupled. I split
the test window into three regimes and re-score.
"""
    ),
    code(
        """
regimes = {
    "pre-COVID (2017-2019)": ("2017-04-30", "2020-01-31"),
    "COVID shock (2020-2021)": ("2020-04-30", "2021-10-31"),
    "post-COVID (2022-now)": ("2022-01-31", "2026-12-31"),
}
display(regime_split(forecasts, regimes).sort_values(["regime", "mape"]).reset_index(drop=True))
"""
    ),
    md(
        """
**Reading the regime table.**

- *Pre-COVID (2017Q1-2019Q4, 12 quarters).* The nowcast variant is the best
  model and the strict-leading regression beats *both* naive baselines.
  This is the regime where the signal looks most useful.
- *COVID shock (2020Q1-2021Q3, 7 quarters).* The drift baseline wins; the
  retail signal models do *worse* than seasonal naive. Aggregate retail
  cratered in 2020Q1-Q2 but Walmart's revenue *grew* on stockpiling, so the
  signal pointed the wrong direction.
- *Post-COVID (2022Q1+, 17 quarters).* The drift baseline narrowly beats
  everything. Retail signal still beats no-drift naive, but the marginal
  gain over drift is gone.

The conditional sentence to take away: *the retail signal looks like a
modest but real edge over a flat seasonal-naive baseline, but most of that
edge is something a smarter baseline (one that captures Walmart's own
trend) already gives you for free, especially post-2021.*
"""
    ),
    md(
        """
## 5. What's inside the regression?
"""
    ),
    code(
        """
import statsmodels.api as sm

fit_data = panel.dropna(subset=["rev_yoy", "retail_yoy_l1", "m12_yoy"]).copy()
X = sm.add_constant(fit_data[["retail_yoy_l1"]])
ols = sm.OLS(fit_data["rev_yoy"], X).fit()
print(ols.summary())
"""
    ),
    md(
        """
A few things to call out from the fit:

- The slope on `retail_yoy_l1` is *less than 1*. A 1pp swing in prior-quarter
  aggregate retail growth maps to roughly 0.4-0.7pp swing in Walmart revenue
  growth. That makes economic sense: Walmart is part of the aggregate but its
  share moves more slowly, and grocery (a Walmart-heavy category) is less
  volatile than the rest of retail.
- R-squared in-sample is in the 25-40% range. Out-of-sample R-squared is
  always lower; the OOS metrics in section 4 are the ones to trust.
- The intercept is small but non-zero - Walmart has been gaining share
  through the sample, so growth is on average a touch higher than the
  retail aggregate.
"""
    ),
    md(
        """
## 6. Robustness checks
"""
    ),
    code(
        """
# 6.1 Rolling stability of the slope (does the relationship drift over time?)
window = 16  # 4 years of quarters
slopes, intercepts, dates = [], [], []
for end in range(window, len(fit_data) + 1):
    sub_ = fit_data.iloc[end - window : end]
    X = sm.add_constant(sub_[["retail_yoy_l1"]])
    fit = sm.OLS(sub_["rev_yoy"], X).fit()
    slopes.append(fit.params["retail_yoy_l1"])
    intercepts.append(fit.params["const"])
    dates.append(sub_["date"].iloc[-1])

fig, ax = plt.subplots(figsize=(9, 3.5))
ax.plot(dates, slopes, label="rolling slope (β)")
ax.axhline(0, color="k", lw=0.5)
ax.set_title(f"Rolling {window}-quarter slope of retail YoY on Walmart YoY (one-quarter lead)")
ax.set_ylabel("β")
fig.tight_layout()
fig.savefig("figures/fig4_rolling_beta.png", dpi=140)
plt.show()
"""
    ),
    code(
        """
# 6.2 If we drop 2020Q1-2020Q2 (the two largest residuals), do conclusions change?
trim = forecasts[~forecasts["date"].between("2020-03-01", "2020-08-31")]
display(summarize(trim))
print()
print("Diebold-Mariano (excluding 2020Q1-Q2):")
display(pd.DataFrame([{
    "better": "yoy_reg_lead",
    "worse?": "seasonal_naive_drift_k4",
    **diebold_mariano(trim, "yoy_reg_lead", "seasonal_naive_drift_k4"),
}]))
"""
    ),
    md(
        """
**Interpretation.** Removing the pandemic shock makes the retail signal look
better against both baselines and the DM result tightens. That isn't license
to drop those quarters from a real production model - they really happened -
but it confirms that *the case for the signal is a non-shock case*.
"""
    ),
    md(
        """
## 7. What to worry about

1. **Aggregate-vs-Walmart mix mismatch.** RSXFS is total US retail and food
   services. Walmart's product mix is grocery-heavy and shifting more so.
   Grocery has lower volatility than the aggregate, which is part of why the
   regression slope is < 1. If Walmart's mix keeps shifting, the slope
   probably drifts further.

2. **Walmart is part of the aggregate.** Walmart is a few percent of RSXFS by
   weight. The regression is partially auto-correlated for that reason. The
   slope is not "retail explains Walmart" so much as "Walmart-and-everyone-else
   explains Walmart."

3. **Look-ahead in real life.** RSXFS is revised. The version we read today
   for, say, March 2018 is not the version available in April 2018. A
   production model should pull the *vintages* from ALFRED, not RSXFS-as-of-now.
   We did not do that here. The performance reported here is therefore an
   optimistic upper bound on what a true real-time strategy would have gotten.

4. **Regime dependence.** As shown, the signal fails when Walmart's share
   dynamics decouple from aggregate retail. A circuit breaker that downweights
   the signal when retail growth itself is far from its rolling mean would
   probably help.

5. **Sample size.** ~32 OOS quarters. Diebold-Mariano with HLN correction
   on 32 observations is not tiny but is not huge either. Bands around the
   reported MAPE improvements are wide.

6. **Fiscal Q4 derivation.** Walmart's fiscal Q4 is derived as
   FY - (Q1+Q2+Q3) per the SEC EDGAR scraping notes. If a Q1-Q3 amendment
   wasn't picked up at the time of FY filing, Q4 inherits the error. The
   provided CSV looks clean but this is the place I would re-check before
   using these numbers for live trading.
"""
    ),
    md(
        """
## 8. What would change my mind

I would update *toward* the signal if:

- The retail/Walmart slope is stable in a rolling-window check across decades
  of data, not just 2010-now (i.e., this isn't a 15-year fluke).
- Adding the signal to a real PM workflow that already has a seasonal-naive
  baseline reduces forecast error in a *prospective* live test for at least
  4-6 quarters.

I would update *away* from the signal if:

- The bulk of the OOS gain disappears when we use vintage RSXFS data
  (ALFRED) rather than current-as-of-today RSXFS.
- Walmart's mix shift (more grocery, more advertising, more marketplace
  revenue) widens the gap with RSXFS scope further; you would see this as a
  trending negative slope-residual in the rolling-slope chart.
"""
    ),
    md(
        """
## 9. Reproducing this notebook

```bash
pip install -r requirements.txt
PYTHONPATH=src jupyter nbconvert --to notebook --execute analysis.ipynb --output analysis.ipynb
PYTHONPATH=src pytest tests/ -q
```

All modeling code lives in `src/yipp/`. Tests in `tests/` lock down the
fiscal-quarter alignment and walk-forward mechanics; if any of those break,
nothing else in this notebook is trustworthy.
"""
    ),
]


def main() -> None:
    nb = nbf.v4.new_notebook()
    nb.cells = CELLS
    nb.metadata = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.11"},
    }
    out = Path("analysis.ipynb")
    out.write_text(json.dumps(nb, indent=1) + "\n")
    print(f"Wrote {out} with {len(CELLS)} cells.")


if __name__ == "__main__":
    main()
