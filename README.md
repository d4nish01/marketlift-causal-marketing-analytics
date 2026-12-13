# MarketLift - Customer Intelligence and Causal Marketing Analytics

Which customers are worth e-mailing? Not the ones most likely to buy - the ones whose purchase
depends on the e-mail. This project answers that question end to end on a real randomised marketing
experiment: data engineering, SQL analytics, A/B testing, predictive modelling, causal machine
learning, budget optimisation, a dashboard and a business recommendation.

Every number in this README comes from an executed pipeline run. Artefacts are committed under
`artifacts/` and `reports/`, and the pipeline reproduces them from the raw data with fixed seeds.

---

## 1. Business problem

An e-commerce retailer sends promotional e-mails to its customer base. Two costs compete:

* sending to everyone wastes budget on customers who would have bought anyway;
* a response model ranks customers by purchase probability, but high-probability customers are often
  precisely the ones who did not need the nudge.

The project estimates **incremental** effect - who buys *because of* the campaign - and converts that
into a targeting rule, a budget, and a measured ROI.

Questions answered:

1. Which customer segments carry the most business value?
2. Which campaign creative performs better, and by how much?
3. Which customers respond because of the campaign rather than regardless of it?
4. How should budget be allocated across reach levels?
5. Does causal machine learning beat conventional propensity targeting?

## 2. Dataset

**Hillstrom MineThatData e-mail experiment (2008).** 64,000 customers who purchased in the previous
twelve months, randomised into three arms of roughly equal size:

| Arm | Customers | Treatment |
| --- | --- | --- |
| Men's e-mail | 21,307 | promotional e-mail featuring men's merchandise |
| Women's e-mail | 21,387 | promotional e-mail featuring women's merchandise |
| No e-mail (control) | 21,306 | no campaign |

Outcomes are measured over the two weeks after the campaign: `visit`, `conversion`, `spend`.
Pre-treatment features: recency (months since last purchase), 12-month historical spend and its band,
men's/women's merchandise flags, new-customer flag, zip-code class and acquisition channel.

Source: `http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv`
(MD5 `0af45f3c7ee495ed5654b398b1aab809`, committed under `data/raw/`). The dataset is a public teaching
dataset released by Kevin Hillstrom for the MineThatData challenge. No synthetic data is used anywhere.

The Criteo Uplift Prediction dataset is the documented next step for large-scale validation; it is not
part of the reported results. Its availability, licence (CC BY-NC-SA 4.0), schema and treatment
definitions are recorded in `docs/DATASETS.md`, including why it was not executed here.

## 3. Results at a glance

Measured on all 64,000 randomised customers:

| Metric | Control | Women's e-mail | Men's e-mail |
| --- | --- | --- | --- |
| Visit rate | 10.62% | 15.14% (+4.52 pp) | 18.28% (+7.66 pp) |
| Conversion rate | 0.573% | 0.884% (+0.311 pp) | 1.253% (+0.681 pp) |
| Revenue per customer | $0.65 | $1.08 (+$0.42) | $1.42 (+$0.77) |

* Relative conversion lift: **+54.3%** (women's, p = 0.00016) and **+118.8%** (men's, p < 0.0001),
  both surviving Holm correction across outcomes.
* Pooled effect of receiving any e-mail: **+0.495 pp** conversion (bootstrap 95% CI 0.357-0.632 pp).
* Men's e-mail is roughly **twice** as effective as women's; the difference between creatives is
  itself significant (see `reports/tables/08_arm_effects.csv`).
* The campaign is profitable at a $0.10 cost per e-mail, but **targeting lifts ROI from 1.29x to 3.90x**
  at the same or better net contribution.

Targeting comparison on the held-out randomised test set (12,801 customers):

| Strategy | Reach | Incremental conversion rate | Net contribution | ROI |
| --- | --- | --- | --- | --- |
| No campaign | 0% | - | $0 | - |
| Everyone | 100% | 0.495% | $1,644 | 1.29x |
| Propensity (best response model) | 60% | 0.721% | $1,809 | 2.36x |
| Uplift (S-learner) | 40% | 1.054% | $1,999 | 3.90x |

Financial figures use stated assumptions ($0.10 per e-mail, 40% gross margin, $116.36 average order
value) and are reported separately from measured lift throughout.

## 4. What the analysis found

1. **The creative matters more than the targeting model.** Men's e-mail nearly doubles conversion;
   women's e-mail lifts it by half. Any targeting policy should first choose the better creative.
2. **Causal targeting beats propensity targeting in point estimates, not yet with statistical
   separation.** The S-learner's Qini coefficient is 0.00112 versus 0.00081 for propensity, and its
   top-20% incremental lift is 1.52 pp versus 1.23 pp. The paired bootstrap intervals overlap
   (0.81-2.27 pp), so the honest claim is "consistent advantage, not proven superiority at this
   sample size" - the test set contains only 118 conversions.
3. **Response models are weak, and that is the point.** The best response model reaches ROC-AUC 0.634
   and PR-AUC 0.0159 against a 0.91% base rate. Purchase intent is mostly not predictable from these
   features, which is exactly why uplift modelling, not propensity ranking, is the right tool.
4. **Effect heterogeneity is not detectable.** None of the five moderators tested (value tier,
   recency, channel, zip class, category affinity) shows a significant interaction after correction.
   Segment-level targeting claims in this dataset are not supported by the data; the model earns its
   keep through individual-level ranking, not through segment stories.
5. **The financial recommendation is robust to assumptions.** Blanket mailing stays profitable only
   while e-mail costs stay low; as cost rises, the optimal reach shrinks and the uplift policy
   degrades more slowly than blanket or propensity targeting (see `reports/figures/15_sensitivity.png`).

## 5. Repository structure

```
marketlift/
├── config/config.yaml          every tunable: source, splits, seeds, business assumptions
├── data/raw/                   committed raw CSV with checksum provenance
├── data/processed/             Parquet snapshot and DuckDB database (regenerated)
├── sql/                        analytical SQL: dimension/fact, segmentation, readouts
├── src/marketlift/
│   ├── data/                   ingestion, validation, feature engineering
│   ├── stats/                  A/B tests, bootstrap, power, heterogeneity
│   ├── models/                 response models and causal learners
│   ├── evaluation/             classification, Qini/AUUC, policy value
│   ├── optimization/           targeting strategies, budgets, sensitivity
│   ├── reporting/              figures, tables, report assembly
│   └── pipeline.py             stage runner
├── notebooks/                  executed EDA, experimentation, modelling notebooks
├── dashboard/app.py            five-page Streamlit dashboard
├── excel/                      Excel business-analysis workbook and its builder
├── reports/                    executive report, technical report, figures, tables
├── docs/                       data dictionary, architecture, interview pack, Power BI assets
├── scripts/verify_claims.py    re-derives every headline number and asserts it matches
├── tests/                      pytest suite
└── .github/workflows/ci.yml    tests plus a data/SQL reproduction run
```

## 6. Method

### 6.1 Data preparation
Schema validation, missing-value analysis (none), duplicate investigation (7,130 identical feature
vectors - expected from a coarse feature space, retained because each row is a distinct customer),
outcome consistency checks (`spend > 0` implies `conversion = 1`), dtype optimisation, and
randomisation checks: maximum standardised mean difference across pre-treatment covariates is 0.009
and assignment is independent of zip class (p = 0.53) and channel (p = 0.84).

Features: recency, historical spend and its log, spend per month of relationship, spend band (ordinal),
category flags, both-category flag, new-customer flag, zip class, channel, multichannel flag.
Value tiers are quartiles of historical spend.

Splits: 60/20/20 train/validation/test, stratified on arm x conversion, fixed seed. The test split is
touched once, for reporting.

### 6.2 Experimentation
Two-proportion z-tests with Newcombe hybrid-score intervals, Welch tests for spend, a stratified
bootstrap (5,000 replicates) for the pooled effect, power and minimum-detectable-effect analysis,
Holm correction for multiple outcomes and segments, and likelihood-ratio tests for effect
heterogeneity.

### 6.3 Response models
Logistic regression, Random Forest, LightGBM and XGBoost, tuned with Optuna on 3-fold cross-validated
PR-AUC, selected on validation PR-AUC, then isotonic-calibrated and evaluated once on the test split.

### 6.4 Causal models
Five estimators of `tau(x) = P(Y=1|T=1,X) - P(Y=1|T=0,X)`: S-learner, T-learner, X-learner, a
cross-fitted doubly robust learner, and an EconML causal forest. Evaluation uses Qini, AUUC,
uplift@k, IPW policy value, paired bootstrap intervals and treatment-effect calibration - never
classification accuracy.

### 6.5 Decision layer
Five strategies (none, everyone, random, propensity, uplift) evaluated across reach levels with
inverse-propensity-weighted policy value, then translated into revenue, cost, net contribution and
ROI under explicit assumptions, with a cost x margin sensitivity grid.

## 7. Installation and reproduction

```bash
git clone <repository-url>
cd marketlift
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

# full pipeline (data -> SQL -> EDA -> statistics -> models -> policy -> reports -> Excel)
python -m marketlift.pipeline --stage all

# or stage by stage
python -m marketlift.pipeline --stage ingest,sql,eda,stats
python -m marketlift.pipeline --stage predictive --models lightgbm
python -m marketlift.pipeline --stage uplift --models s_learner
python -m marketlift.pipeline --stage policy,reports,excel
```

The modelling stages are checkpointed per model because the reference run was produced on a
single-core machine; each checkpoint is reused by the finalising stage.

Run the tests and the dashboard:

```bash
pytest -q
streamlit run dashboard/app.py
```

Everything is deterministic: `config/config.yaml` fixes the split seed (42), model seeds and the
Optuna sampler seed. Re-running produces the same tables and figures.

## 8. Deliverables

| Deliverable | Location |
| --- | --- |
| Executive business report | `reports/EXECUTIVE_REPORT.md` |
| Technical methodology report | `reports/TECHNICAL_REPORT.md` |
| Dashboard (5 pages) | `dashboard/app.py` |
| Excel business analysis workbook | `excel/MarketLift_Business_Analysis.xlsx` |
| Executed notebooks | `notebooks/01_eda.ipynb` ... `04_causal_modelling.ipynb` |
| Data dictionary | `docs/DATA_DICTIONARY.md` |
| Architecture diagram | `docs/ARCHITECTURE.md`, `reports/figures/00_architecture.png` |
| Power BI assets (DAX, Power Query) | `docs/powerbi/` |
| Interview pack (bullets, script, 20 Q&A) | `docs/INTERVIEW_PACK.md` |
| Figures and tables | `reports/figures/`, `reports/tables/` |

## 9. Dashboard

Five pages: Executive Overview, Customer Intelligence, Experimentation, Machine Learning, Marketing
Strategy. The app reads only pipeline artefacts, so it cannot display a number that was not produced
by an executed run.

Power BI is not authored in this environment. Instead the repository ships dashboard-ready extracts,
documented DAX measures and Power Query M scripts in `docs/powerbi/`, and a working Streamlit
dashboard. No `.pbix` file is claimed.

## 10. Key figures

| Figure | What it shows |
| --- | --- |
| `01_arm_outcomes.png` | Visit, conversion and revenue by arm |
| `03_revenue_concentration.png` | Top 20% of customers hold 53.7% of historical value |
| `05_lift_heatmap.png` | Men's e-mail lift by value tier and recency |
| `09_calibration.png` | Calibrated response probabilities |
| `11_qini_curves.png` | Qini curves for all causal models plus propensity |
| `14_budget_curves.png` | Net contribution by strategy and reach |
| `15_sensitivity.png` | Optimal reach and net contribution across cost and margin |

## 11. Limitations

* **Two-week window.** Outcomes cover 14 days; longer-run effects, unsubscribes and brand effects are
  unobserved.
* **No purchase frequency.** The dataset has recency and monetary value but no frequency count, so RFM
  is reduced to R and M, and CLTV is not computed. Historical spend is used as the customer-value
  measure, with that limitation stated wherever it appears.
* **Conversion is rare.** 578 conversions in 64,000 customers means uplift estimates are noisy; the
  test split alone has 118 conversions, which is why model comparisons are reported with bootstrap
  intervals rather than single numbers.
* **Financial layer is assumption-driven.** E-mail cost, margin and average order value are not in the
  dataset. They are configurable in `config/config.yaml` and in the Excel workbook, and every
  financial table is labelled accordingly.
* **No Criteo run.** The Criteo uplift dataset (13.9M rows, ~300 MB) was reviewed for schema and
  licensing but not executed here; single-core runtime made a defensible full run impractical. The
  pipeline is dataset-agnostic, but no Criteo numbers are claimed.
* **Randomisation validity is assumed.** Balance checks pass, but the original assignment mechanism
  cannot be audited from the data alone.

## 12. Reproducibility and integrity

* Raw data committed with MD5; ingestion fails loudly on a checksum mismatch.
* All seeds fixed; splits deterministic; model selection isolated from the test set.
* Every table and figure is regenerated by the pipeline; nothing is hand-edited.
* Negative and inconclusive results are reported as such (weak response signal, overlapping uplift
  intervals, no significant heterogeneity).
* `python scripts/verify_claims.py` re-derives 18 headline numbers straight from the raw data and fails
  if any differs from what the README, reports and resume bullets claim.

## 13. Author

Md Danish - Integrated B.Tech (IT) + MBA, ABV-IIITM Gwalior.
