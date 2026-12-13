# MarketLift - Technical methodology report

This document records what was built, why each choice was made, and what the results actually support.
It is written so that an interviewer can pick any number and trace it to a file.

## 1. Experimental design

64,000 customers, randomised 1:1:1 into men's e-mail, women's e-mail and no e-mail. Outcomes:
`visit`, `conversion`, `spend`, measured over 14 days.

Randomisation quality was verified before any modelling:

| Check | Result |
| --- | --- |
| Arm sizes | 21,307 / 21,387 / 21,306 (max-min share difference 0.13%) |
| Max absolute standardised mean difference, pre-treatment covariates | 0.009 |
| Assignment vs zip class | chi-square p = 0.53 |
| Assignment vs channel | chi-square p = 0.84 |
| Missing values | 0 |
| Outcome consistency | 0 rows with spend > 0 and no conversion |

## 2. Data preparation

* Schema and dtype checks, duplicate investigation (7,130 identical feature vectors, retained: each row
  is a distinct customer and the feature space is coarse), outlier review of `history` (max $3,345.93,
  kept: legitimate high-value customers, and tree models are robust to the tail).
* Feature engineering: `history_log`, `history_per_month`, ordinal spend band, category flags,
  multichannel flag, recency band, value-tier quartiles.
* Storage: Parquet snapshot plus a DuckDB database with a dimension/fact split.
* Splits: 60/20/20, stratified on arm x conversion, seed 42. The test split is evaluated once.

## 3. Statistical analysis

All inference on the full randomised sample; the test split is reserved for model evaluation.

| Outcome | Arm | Control | Treated | Absolute effect | 95% CI | p (Holm) |
| --- | --- | --- | --- | --- | --- | --- |
| Conversion | Women's | 0.573% | 0.884% | +0.311 pp | 0.150 to 0.475 pp | 0.00016 |
| Conversion | Men's | 0.573% | 1.253% | +0.681 pp | 0.501 to 0.864 pp | < 0.0001 |
| Visit | Women's | 10.62% | 15.14% | +4.52 pp | 3.89 to 5.16 pp | < 0.0001 |
| Visit | Men's | 10.62% | 18.28% | +7.66 pp | 7.00 to 8.32 pp | < 0.0001 |
| Spend | Women's | $0.653 | $1.077 | +$0.424 | $0.169 to $0.680 | 0.0011 |
| Spend | Men's | $0.653 | $1.423 | +$0.770 | $0.485 to $1.055 | < 0.0001 |

* Pooled effect of any e-mail: +0.495 pp conversion, stratified bootstrap 95% CI 0.357-0.632 pp
  (5,000 replicates).
* Creative head-to-head: men's vs women's +0.369 pp conversion (95% CI 0.175-0.566 pp, p = 0.0002).
* Power: minimum detectable effect at 80% power is 0.177 pp (31% relative). The observed effect is
  therefore not a power artefact, but a 20% relative improvement would have needed roughly 74,900
  customers per arm - important when reading the segment-level nulls.
* Multiple comparisons: Holm correction across arms and outcomes; segment tests corrected within each
  dimension.
* Heterogeneity: likelihood-ratio tests on treatment x moderator for value tier (p = 0.56), recency band
  (p = 0.13), channel (p = 0.58), zip class (p = 0.61), category affinity (p = 0.46). **No moderator is
  significant.** The honest conclusion is that segment-level effect modification is not detectable here,
  not that it is absent.
* Spend decomposition: the men's incremental revenue per customer ($0.770) divided by incremental
  conversion rate (0.681 pp) implies an average order value of $113.13, close to the observed $116.36,
  which corroborates the revenue mechanism.

## 4. Response models

Four families, tuned with Optuna on 3-fold cross-validated PR-AUC (14 trials for the boosted models,
9 for Random Forest, fixed configuration for the reference forest), selected on validation PR-AUC.

| Model | CV PR-AUC | Validation PR-AUC | Test PR-AUC | Test ROC-AUC |
| --- | --- | --- | --- | --- |
| Logistic regression | 0.0151 | 0.0163 | 0.0167 | 0.652 |
| Random Forest (fixed config) | - | 0.0140 | 0.0161 | 0.603 |
| LightGBM | 0.0130 | 0.0157 | 0.0181 | 0.634 |
| XGBoost (selected) | 0.0153 | 0.0173 | 0.0149 | 0.618 |

Calibrated XGBoost on test: PR-AUC 0.0159, ROC-AUC 0.634, log loss 0.0510, Brier 0.0090,
expected calibration error 0.0016 (0.0024 uncalibrated), precision in the top decile 1.95% against a
0.91% base rate (2.14x lift).

Interpretation: the signal is weak. ROC-AUC near 0.63 is typical for purchase prediction from
demographic and RFM features, and it is the reason a propensity-only strategy leaves money on the table.

## 5. Causal models

Treatment = any e-mail (2:1 against control). All learners use one-hot encoded features and LightGBM
base learners (400 trees, learning rate 0.03, 31 leaves) unless stated.

| Model | Mean predicted effect (test) | Qini | Qini 95% CI | Uplift@20% | Policy value @20% |
| --- | --- | --- | --- | --- | --- |
| S-learner | 0.497 pp | 0.00112 | 0.00010 to 0.00211 | 1.50 pp | 1.52 pp |
| Propensity (reference) | - | 0.00081 | 0.00003 to 0.00162 | 1.17 pp | 1.23 pp |
| T-learner | 0.599 pp | 0.00075 | -0.00018 to 0.00171 | 1.27 pp | 1.29 pp |
| X-learner | 0.495 pp | 0.00061 | -0.00026 to 0.00176 | 1.13 pp | 1.17 pp |
| Causal forest (EconML) | 0.508 pp | 0.00055 | -0.00053 to 0.00147 | 0.91 pp | 0.94 pp |
| DR-learner | 0.478 pp | 0.00038 | -0.00062 to 0.00149 | 0.88 pp | 0.88 pp |

Average-treatment-effect recovery: the experimental ATE is 0.495 pp; learner estimates range from
0.478 pp (DR) to 0.599 pp (T-learner), so all recover the level but only the S-, X- and DR-learners are
within 0.02 pp.

**Honest reading.** The S-learner has the best point estimates on every metric, but its interval
overlaps propensity's. With 118 conversions in the test split, a difference of 0.3 pp in top-20% uplift
is not separable from noise. The correct claim is a consistent ordering, not a proven win. This is
exactly the kind of result that should be reported as inconclusive rather than dressed up.

Effect calibration by decile (`tables/14_tau_calibration.csv`) shows the predicted ordering is broadly
monotone in observed IPW uplift but compressed: predicted effects span a wider range than observed,
which is expected for tree-based learners on a rare outcome.

## 6. Decision layer

Policy value uses inverse propensity weighting with the known assignment probability (2/3 treated),
evaluated on the held-out randomised test set. Financial translation uses $0.10 per send, 40% margin and
$116.36 average order value.

| Strategy | Optimal reach | Incremental conversions | Net contribution | ROI | Cost per incremental conversion |
| --- | --- | --- | --- | --- | --- |
| No campaign | 0% | 0 | $0 | - | - |
| Everyone | 100% | 62.8 | $1,644 | 1.29x | $20.37 |
| Propensity | 60% | 55.4 | $1,809 | 2.36x | $13.87 |
| Uplift | 40% | 53.9 | $1,999 | 3.90x | $9.49 |

Breakeven incremental conversion rate at these assumptions: 0.215%, well below the measured 0.495%,
which is why blanket mailing is profitable at low send costs and why targeting matters more as cost
rises.

## 7. Validation and testing

* 24 pytest tests: feature engineering invariants, leakage prevention, split determinism and
  stratification, statistics against statsmodels references, uplift metric direction and scale,
  top-k mask behaviour (a regression test for a bug found during development), and artefact
  consistency (reported ATE must equal the ATE recomputed from the Parquet file).
* GitHub Actions runs the test suite and reproduces the ingest and SQL stages on every push.
* The pipeline is idempotent: every stage can be re-run and rewrites its artefacts.

## 8. Limitations and threats to validity

1. **Sample size for uplift.** 578 conversions total, 118 in the test split. Uplift comparisons are
   underpowered; the paper-level conclusion is directional.
2. **Single experiment, single retailer, 2008.** External validity is limited. The method transfers;
   the numbers should be re-estimated on current data.
3. **No long-run outcomes.** Unsubscribes, fatigue and delayed purchases are unobserved, and repeated
   campaigns would change the incremental effect.
4. **Binary treatment for uplift.** The models pool both creatives; per-creative effects are analysed
   separately but not modelled jointly, so a joint creative-plus-targeting policy is out of scope.
5. **Financial assumptions.** Cost, margin and AOV are not in the dataset; they are parameterised and
   stress-tested rather than assumed away.
6. **No Criteo validation run.** The pipeline is dataset-agnostic but the large-scale run was not
   executed; no Criteo numbers are claimed.
