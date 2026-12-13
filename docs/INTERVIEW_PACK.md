# Interview pack

Everything here is derived from the executed pipeline. If a number is quoted, the file that produced it
is named, so any claim can be defended line by line.

## 1. Resume bullets (ATS-friendly)

> **Causal Marketing Analytics Project - MarketLift** (Python, SQL/DuckDB, LightGBM, EconML, Streamlit)
>
> * Built an end-to-end incrementality analysis on a 64,000-customer randomised e-mail experiment,
>   estimating a +0.68 pp conversion lift for the men's creative (p < 0.001) and +0.31 pp for the
>   women's creative, with bootstrap confidence intervals.
> * Implemented five uplift models (S-, T-, X-, DR-learner and a causal forest) and evaluated them with
>   Qini, AUUC and inverse-propensity policy value; the best model raised incremental conversion among
>   the top 20% of customers to 1.52 pp versus 1.23 pp for propensity targeting.
> * Built a DuckDB SQL layer (window functions, CTEs, customer segmentation) and four tuned response
>   models (best ROC-AUC 0.63, PR-AUC 0.016 at a 0.9% base rate), then converted the results into a
>   targeting policy with 3.90x ROI against 1.29x for blanket mailing.
> * Automated ingestion, validation, modelling and reporting with pytest and GitHub Actions; every
>   metric in the reports regenerates from the raw data with fixed seeds.

## 2. Two-minute explanation

"I built a causal marketing analytics project on a public randomised e-mail experiment with 64,000
customers, split into men's e-mail, women's e-mail and a no-contact control.

The business question was not 'who will buy' but 'whose purchase depends on the e-mail'. Those are
different questions, and confusing them is expensive: the customers most likely to buy are often the
ones who would have bought anyway.

I started by validating the randomisation - arm sizes, covariate balance, outcome consistency - then
measured the effect. The men's creative lifted conversion from 0.57% to 1.25%, roughly doubling it, and
the women's creative lifted it by about half. Both are significant, and the men's creative is
significantly better than the women's.

Then I built two modelling layers. First conventional response models - logistic regression, random
forest, LightGBM and XGBoost - tuned on cross-validated PR-AUC because conversions are under 1%. The
best reached a ROC-AUC of 0.63, which is honest: purchase intent is weakly predictable from these
features. Second, five uplift models that estimate each customer's incremental effect, evaluated with
Qini curves, uplift at the top 20%, and policy value using inverse propensity weighting on a held-out
randomised test set.

The uplift model's point estimates beat propensity targeting - 1.52 versus 1.23 percentage points of
incremental lift in the top 20% - but the confidence intervals overlap, so I report it as a consistent
advantage rather than a proven win. With 118 conversions in the test set, claiming more would be
dishonest.

Finally I translated it into money. At ten cents per e-mail and a 40% margin, mailing everyone returns
1.29x, while targeting the top 40% by predicted uplift returns 3.90x with higher net contribution. I
tested that against a cost and margin sensitivity grid, built a five-page dashboard, an Excel model
where the assumptions are live cells, and automated the whole thing so every number regenerates."

## 3. Twenty interview questions with answers

**1. Why uplift modelling instead of a response model?**
A response model estimates P(buy | features). Targeting on it selects customers who buy often, many of
whom would have bought anyway. Uplift estimates P(buy | treated) - P(buy | not treated), which is the
quantity the campaign is paid for. In this data the two rankings correlate at only 0.17, so they
genuinely select different people.

**2. How did you validate that the experiment was randomised properly?**
Arm sizes within 0.13% of each other, maximum standardised mean difference of 0.009 across pre-treatment
covariates, and chi-square independence tests against zip class (p = 0.53) and channel (p = 0.84). All
of it runs before modelling and fails loudly if violated.

**3. Why is PR-AUC the right selection metric here?**
The positive rate is 0.9%. ROC-AUC stays high even when the model is useless at ranking the positive
class, because true negatives dominate. PR-AUC focuses on the positive class, which is the only part
that matters commercially.

**4. Your ROC-AUC is only 0.63. Is the model useless?**
It is weak but not useless: precision in the top decile is 1.95% against a 0.91% base rate, so it
concentrates buyers by about 2x. The honest conclusion is that purchase intent is mostly not captured
by these features, which is exactly why the project moves to uplift rather than trying to squeeze more
AUC out of the response model.

**5. What is a Qini curve, precisely?**
Sort customers by predicted effect. At each depth k, plot the treated conversion rate within the top k
minus the control conversion rate within the top k, each scaled by the total arm size. A random ranking
produces a straight line ending at the ATE. The area between the model curve and that line is the Qini
coefficient, in conversions per customer. Mine is 0.00112 for the S-learner.

**6. Why not evaluate uplift models with accuracy or AUC?**
Because the target is a difference between two potential outcomes, and only one is observed per
customer. Accuracy measures how well you predict the observed outcome, which is dominated by the
control response. A model can have great AUC and a flat Qini curve - it predicts who buys, not who is
persuaded.

**7. What is the difference between ATE and CATE, and which do you report?**
ATE is the average effect across the population - here +0.495 pp. CATE is the effect for a subgroup or
an individual, tau(x). I report ATE for the experiment and CATE for targeting, and I check that the
learners recover the ATE: the S-learner estimates 0.497 pp against an experimental 0.495 pp.

**8. How do you know your uplift model is not just fitting noise?**
Three ways: the test split is randomised and never used for selection; the Qini bootstrap interval is
entirely positive for the S-learner (0.00010 to 0.00211); and the effect calibration table shows
predicted deciles line up with observed IPW uplift, though compressed. I also report the learners that
fail - the DR-learner's interval includes zero.

**9. Your uplift and propensity intervals overlap. Why claim uplift is better?**
I do not claim superiority. I report the point estimates and say the difference is not statistically
separated at this sample size. The reason to still prefer uplift is decision-theoretic: it optimises
the right quantity, and the point estimates are consistent across every metric.

**10. How is policy value estimated?**
With inverse propensity weighting on the held-out randomised set: for each targeted customer, take
y/e if treated and -y/(1-e) if control, where e is the known assignment probability (2/3). That is
unbiased under randomisation, unlike simply averaging model predictions, which trusts the model.

**11. What is the difference between the IPW and direct-method estimates?**
IPW uses only observed outcomes and the known assignment probability, so it is unbiased but noisy.
The direct method averages predicted effects, which is low-variance but biased if the model is wrong. I
report IPW as the primary number and the direct method as a cross-check.

**12. How did you choose the targeting fraction?**
By maximising net contribution across a grid of reach levels, with cost, margin and average order value
as explicit inputs. At $0.10 per send the optimum is 40% reach; at $0.40 it falls to about 25%. The
sensitivity grid shows the whole surface rather than a single answer.

**13. Why is blanket mailing still profitable in your analysis?**
Because the measured average effect (0.495 pp) is well above the breakeven rate (0.215%) at ten cents
per e-mail and a 40% margin. The case for targeting is not that blanket mailing loses money - it is
that targeting produces more net contribution with 60% fewer sends.

**14. What is the biggest threat to validity?**
Sample size for the uplift comparison: 118 conversions in the test set. The second is external
validity - one retailer, one 2008 experiment, one two-week window. The method transfers; the numbers
need re-estimation.

**15. Did you find any segment where the campaign works much better?**
No, and I say so explicitly. Five moderators were tested with likelihood-ratio tests and Holm
correction; the smallest p-value is 0.13 for recency. Reporting segment stories from this data would be
overfitting to noise.

**16. How did you prevent data leakage?**
Features are pre-treatment only - no visit, no conversion, no spend. Value tiers come from historical
spend, which precedes the campaign. Splits are stratified and fixed before any model is fit; the test
split is touched once, for reporting; hyper-parameters are chosen on validation PR-AUC only.

**17. Why five uplift models instead of one?**
Because the comparison is the point. A single model cannot tell you whether the result is method-specific.
The S-learner wins, the T- and X-learners are close, and the causal forest and DR-learner underperform
here - reporting all five, including the failures, is what makes the winner credible.

**18. What does the SQL layer do that pandas does not?**
It separates analytical logic from Python: dimension/fact tables, a customer-360 view, RFM scoring with
NTILE, Pareto concentration with window frames, and segment-effect pivots with conditional aggregation.
It is also the layer a BI tool would connect to in a real company.

**19. How would you productionise this?**
Score the customer base nightly, store scores with a model version, apply the policy to the next
campaign with a 5-10% holdout, and monitor realised incremental conversions against the predicted
policy value. Retrain quarterly and re-estimate cost and margin monthly, since the optimal reach moves
with them.

**20. What would you do differently with more time?**
Run the Criteo uplift dataset for large-scale validation, add a cost-sensitive policy that optimises per
creative rather than pooling creatives, and use a sequential experiment design so the holdout shrinks as
evidence accumulates instead of staying fixed.

## 4. Conventional prediction versus causal targeting

| Dimension | Conventional response model | Causal uplift model |
| --- | --- | --- |
| Target quantity | P(purchase) | P(purchase if treated) - P(purchase if not) |
| Training signal | All customers, outcome only | Outcomes plus treatment assignment |
| Optimises | Likelihood of purchase | Incremental purchase caused by the campaign |
| Evaluation | ROC-AUC, PR-AUC, calibration | Qini, AUUC, uplift@k, policy value |
| Failure mode | Targets sure things, wastes spend | Noisier, needs randomised data |
| Data requirement | Any labelled history | Experimental or convincingly quasi-experimental data |
| Result here | ROC-AUC 0.634, top-decile lift 2.1x | Qini 0.00112, top-20% incremental lift 1.52 pp |
| Decision value | Who is likely to buy | Whom to pay to contact |

## 5. Skills demonstrated

**Data Analyst:** SQL (joins, CTEs, window functions, conditional aggregation), data quality testing,
experiment readout, confidence intervals, hypothesis testing, multiple-comparison correction, power
analysis, dashboard design, Excel modelling with live formulas, stakeholder reporting.

**Data Scientist:** feature engineering, class-imbalanced classification, hyper-parameter tuning,
probability calibration, uplift modelling, doubly robust estimation, causal forests, bootstrap
inference, policy evaluation, sensitivity analysis, reproducible pipelines, automated testing, CI.

## 6. How to talk about the weak parts

* **Weak response model:** "The signal is genuinely weak. I report ROC-AUC 0.63 rather than hiding it,
  and that result is what motivates the causal layer."
* **Overlapping uplift intervals:** "The advantage is consistent but not statistically separated. With
  118 test-set conversions, claiming more would be dishonest; the right next step is a larger holdout,
  not a stronger claim."
* **No significant heterogeneity:** "I tested five moderators and found nothing. That is a finding, not
  a failure - it rules out the segment story someone might otherwise have sold."
* **Assumption-driven ROI:** "Cost, margin and order value are not in the data. They are parameters,
  not findings, and every financial table says so."
