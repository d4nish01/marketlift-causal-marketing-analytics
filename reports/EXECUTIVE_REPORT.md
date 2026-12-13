# MarketLift - Executive report

**Prepared for:** Head of CRM / Growth
**Question:** should we keep e-mailing the whole base, and if not, whom should we e-mail?
**Evidence:** a randomised experiment on 64,000 customers, two creatives versus no contact, outcomes
measured over two weeks.

---

## 1. The short answer

E-mail works, the men's creative works roughly twice as well, and **targeting the customers whose
purchase depends on the e-mail roughly triples the return on spend compared with mailing everyone**.

| Decision | Recommendation |
| --- | --- |
| Send at all? | Yes. Both creatives beat no contact, significantly. |
| Which creative? | Men's e-mail. +118.8% conversion versus control, against +54.3% for women's e-mail. |
| To whom? | The top 40% ranked by predicted incremental effect, not the customers most likely to buy. |
| Expected economics | Net contribution $1,999 on a 12,801-customer holdout versus $1,644 for blanket mailing, at 3.90x ROI instead of 1.29x. |
| What to watch | Cost per e-mail. Above roughly $0.23, blanket mailing stops paying while targeted sending still does. |

## 2. What the experiment measured

64,000 customers were randomised into three arms of about 21,300 each.

| Metric | Control | Women's e-mail | Men's e-mail |
| --- | --- | --- | --- |
| Visit rate | 10.62% | 15.14% | 18.28% |
| Conversion rate | 0.573% | 0.884% | 1.253% |
| Revenue per customer | $0.65 | $1.08 | $1.42 |
| Incremental conversions | - | +66 | +145 |

The men's creative produces **0.68 extra conversions per 100 customers** and **$0.77 extra revenue per
customer**. Both effects are significant after correcting for multiple comparisons (p < 0.001), and the
gap between the two creatives is itself significant (p = 0.0002).

![Outcomes by arm](figures/01_arm_outcomes.png)

## 3. Who the customers are

The base is concentrated: the **top 20% of customers hold 53.7%** of all historical value, and the top
10% hold 34.7%. Half the base (50.2%) is new in the last twelve months, which explains why historical
spend is a weak guide to future response.

![Revenue concentration](figures/03_revenue_concentration.png)

Value tier matters for response level - top-tier customers convert at 0.85% in control versus 0.36% in
the low tier - but **the campaign's lift does not differ significantly across tiers, recency bands,
channels or zip classes** (smallest interaction p = 0.13). Segment-level targeting stories are not
supported by this experiment. The useful signal is at the individual level, which is why the
recommendation rests on an uplift model rather than on segment rules.

## 4. Why propensity targeting is not enough

A response model that predicts "who will buy" performs respectably but weakly: ROC-AUC 0.634, PR-AUC
0.0159 against a 0.91% base rate, with 2.1x lift in the top decile. Its problem is conceptual: the
customers most likely to buy are largely the ones who would have bought anyway.

The causal models instead estimate each customer's incremental effect. On the holdout set, the best of
them (an S-learner) achieves a Qini coefficient of 0.00112 versus 0.00081 for propensity, and a top-20%
incremental lift of **1.52 pp versus 1.23 pp**. The confidence intervals overlap, so the advantage is
consistent in direction but not statistically proven at this sample size. It is still the right basis
for a decision: it optimises the quantity the business actually pays for.

![Qini curves](figures/11_qini_curves.png)

## 5. What it is worth

Assumptions: $0.10 per e-mail sent, 40% gross margin, $116.36 average order value (measured from the
experiment). Holdout scale: 12,801 customers.

| Strategy | Reach | Incremental conversions | Net contribution | ROI |
| --- | --- | --- | --- | --- |
| No campaign | 0% | 0 | $0 | - |
| Everyone | 100% | 62.8 | $1,644 | 1.29x |
| Propensity top 60% | 60% | 55.4 | $1,809 | 2.36x |
| Uplift top 40% | 40% | 53.9 | $1,999 | 3.90x |

Targeting does not just cut cost, it **reallocates** it: the uplift policy gives up 9 incremental
conversions while removing 60% of sends, and ends with higher net contribution.

![Budget curves](figures/14_budget_curves.png)

Sensitivity: at $0.40 per e-mail the optimal reach falls to about 25%; at a 20% margin the same
policy still contributes positively but blanket mailing does not. The full surface is in
`tables/18_sensitivity_net.csv` and `figures/15_sensitivity.png`.

## 6. Recommendation

1. **Adopt the men's creative as the default.** It dominates on every outcome measured.
2. **Move from propensity ranking to uplift ranking** for send decisions. Keep the propensity model for
   forecasting and for creative personalisation, not for targeting.
3. **Start at 40% reach**, review after four weeks, and let the cost per send decide the next step:
   below $0.15 reach can expand, above $0.25 it should contract.
4. **Instrument incrementality permanently.** Hold back a 5-10% control group in every campaign. Without
   it, the next optimisation cycle is blind, and every future "lift" claim becomes unfalsifiable.
5. **Do not build segment-level rules from this experiment.** The heterogeneity tests do not support
   them; the value is in individual-level ranking.

## 7. Caveats a decision-maker should hear

* Outcomes cover 14 days. Long-run effects, unsubscribes and brand impact are not measured.
* 578 conversions in 64,000 customers is a thin signal. Model differences are reported with intervals,
  and the uplift-versus-propensity gap is not yet statistically separated.
* Cost, margin and order value are business assumptions, not dataset facts. They are configurable in
  `config/config.yaml` and in the Excel workbook, and every financial table states them.
* The dataset is from 2008 and from one retailer. Directionally the method transfers; the specific
  numbers should be re-estimated on current data before being used for a live budget.
