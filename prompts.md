# Prompt log

This is a sanitized log of the prompts I sent to an LLM assistant while building this analysis. The prompts are ordered roughly by when I sent them. I've grouped them by phase. Below the prompts, there's a short retrospective on what the assistant got right, where I had to push back, and how I checked its output.

## Phase 1: setting up

> Read the take-home brief in `take_home_exam_candidate.md` and give me your reading of the question. What is the PM actually asking, in plain English, and what are the three biggest ways a careless answer could be wrong?

> Walmart's fiscal year ends late January. Given the dates in `walmart_revenue.csv` (Jan 31, Apr 30, Jul 31, Oct 31), which calendar months belong to each fiscal quarter? Show me the mapping.

> RSXFS is monthly and seasonally adjusted (SA). Walmart revenue is quarterly and NSA. If I compute YoY growth on both, does the SA/NSA distinction still matter? Walk me through it.

## Phase 2: data alignment

> Write a function `fiscal_quarter_months(end_date)` that returns the three calendar month-end Timestamps that make up the fiscal quarter ending at `end_date`. Handle the January year-end case where the quarter crosses a calendar year.

> Now write `align_to_fiscal_quarters(retail_monthly, revenue)`. I want it to: only return rows where all three calendar months are present in the retail series, sum retail across those three months, and return both the fiscal-quarter sum and the three component months separately so I can build a "nowcast" feature later.

> What's the difference between using contemporaneous retail growth, the prior-quarter retail growth, and just the first two months of the quarter being forecast? Frame each one in terms of when an analyst would actually know the value.

## Phase 3: baselines and models

> What is the *right* naive baseline here? I think there are two reasonable ones: "same quarter last year, flat" and "same quarter last year times average recent growth." Argue for both, and tell me which one a careful PM would actually use as the bar.

> Write `SeasonalNaive` and `SeasonalNaiveDrift` as classes with the same `.fit(train).predict_level(row)` interface. I want them to be drop-in interchangeable with the signal models so I can run them through the same walk-forward loop.

> For the signal model: regress Walmart YoY revenue growth on prior-quarter retail YoY growth, anchor the level forecast to the same-fiscal-quarter-prior-year revenue. Don't predict the level directly. Tell me why I want it this way and not by regressing levels on levels.

> Add a SARIMAX model with retail YoY as exogenous. Default order. Tell me when it can fail to converge and what I should do if it does.

## Phase 4: evaluation

> Write a walk-forward expanding-window evaluator. For each target quarter, fit on everything strictly older, predict, score. The drift baseline needs access to recent YoY history; design the interface so it can get that without polluting the simpler models' API.

> Implement a Diebold-Mariano test for squared-error loss with the Harvey-Leybourne-Newbold small-sample correction. Use horizon h=1. Walk through the formula step by step and tell me what sign convention you're using - I always get confused about which model "wins" when DM is negative vs positive.

> Add a regime split: pre-COVID (2017-2019), COVID shock (2020Q1-2021Q3), post-COVID (2022+). Report per-regime MAPE and MAE on YoY.

## Phase 5: writing it up

> I expected the leading regression to beat the drift baseline. It doesn't, on the full sample. Why? Give me three plausible economic explanations and which one I should lead with in the memo.

> Write a one-page memo to a PM who took stats in college 15 years ago. No equations. Lead with the answer. Two paragraphs of caveats max.

## Phase 6: sanity checks

> Show me how to test that my fiscal-quarter alignment isn't off by one. What is the cheapest test I can write that would catch a January-vs-December mistake?

> If I add 2026Q2 (an empty future quarter) to the panel by mistake, what happens to the walk-forward? Make the code fail loudly instead of silently producing a forecast.

---

## Note on the LLM-assisted workflow (under 200 words)

**What it got right.** Boilerplate (fiscal-quarter month math, the model class skeletons, the walk-forward loop) was fast and mostly correct on the first try. Suggesting the Harvey-Leybourne-Newbold correction on Diebold-Mariano without me asking was good - 36 quarters is small enough that the raw DM statistic over-rejects.

**Where I pushed back.**
1. First draft of the alignment routine summed retail across calendar quarters (Jan-Mar, Apr-Jun, ...). That's wrong for Walmart - their FQ1 is Feb-Apr. I caught it by printing the first row of the panel and noticing that fiscal Q4 2010 (ending Jan 31, 2010) shouldn't include Jan-Mar 2010.
2. First draft of the seasonal-naive *drift* baseline used full-sample mean YoY growth. That's a leak: the baseline at time t was using growth observed after t. I corrected it to use a trailing window (last 4 quarters) at each step.
3. The model initially predicted Walmart revenue *levels* by regressing levels on levels. I rewrote to regress YoY on YoY and anchor the level to last year's same quarter. Levels-on-levels would be dominated by long-run drift and would overstate goodness-of-fit.

**How I checked.** Unit tests (`tests/test_pipeline.py`) lock down the fiscal-quarter alignment, the YoY shift direction, and the seasonal-naive numerical correctness. The notebook also re-runs end-to-end clean (`jupyter nbconvert --execute`), so if any module breaks the whole thing breaks loudly.
