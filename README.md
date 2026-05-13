# YipitData take-home: RSXFS as a leading indicator of Walmart revenue

## Layout

```
.
├── analysis.ipynb            main notebook (executed end-to-end)
├── memo.md                   one-page memo
├── prompts.md                LLM prompt log + retrospective
├── requirements.txt
├── data/
│   ├── retail_sales_fred.csv FRED RSXFS, monthly
│   └── walmart_revenue.csv   Walmart revenue, quarterly
├── src/yipp/                 analysis package (importable, unit-tested)
│   ├── data.py               loading + fiscal-quarter alignment
│   ├── features.py           YoY growth, available-at logic, metrics
│   ├── models.py             baselines + signal models + SARIMAX
│   ├── evaluation.py         walk-forward, DM test, regime split
│   └── figures.py            plotting helpers
├── tests/
│   └── test_pipeline.py      pytest suite that locks down alignment
├── figures/                  PNGs written by the notebook
└── build_notebook.py         build script that emits analysis.ipynb
```

## Reproduce

```bash
pip install -r requirements.txt
PYTHONPATH=src pytest tests/ -q
PYTHONPATH=src jupyter nbconvert --to notebook --execute analysis.ipynb --output analysis.ipynb
```

The notebook is self-contained: it reads from `data/`, writes figures to
`figures/`, and re-creates every number in `memo.md`.

## Headline result

Out-of-sample (36 quarters, 2017Q1-2026Q1, expanding walk-forward):

| Model                                      | MAPE  |
| ------------------------------------------ | ----: |
| Seasonal naive (flat)                      | 4.08% |
| YoY regression with prior-quarter retail   | 2.83% |
| Seasonal naive + drift                     | 2.03% |
| SARIMAX with retail YoY as exog            | 1.95% |

RSXFS clearly beats the simplest naive baseline. It does **not** clearly
beat a drift-adjusted naive baseline. Full discussion in `memo.md` and the
notebook.
