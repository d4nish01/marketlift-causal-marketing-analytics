# Assumptions and their justification

Every assumption that affects a reported number is listed here with its source and where it can be
changed.

## From the dataset

| Assumption | Basis |
| --- | --- |
| Outcomes cover the 14 days after the campaign | Original dataset documentation |
| Assignment is random and independent of customer attributes | Design of the experiment; verified with standardised mean differences (max 0.009) and chi-square tests (p = 0.53 zip class, p = 0.84 channel) |
| `spend` is gross order value, not margin | No margin field exists in the data |
| Each row is a distinct customer | No customer identifier in the source; duplicate feature vectors are expected from the coarse feature space |

## Business assumptions (not in the data)

| Assumption | Value | Why it is reasonable | Where to change it |
| --- | --- | --- | --- |
| Fully loaded cost per e-mail | $0.10 | Typical ESP cost plus creative and platform overhead for a retail programme | `config/config.yaml`, `Targeting` sheet in the Excel workbook |
| Gross margin rate | 40% | Common retail apparel margin; used to convert revenue into profit | same |
| Average order value | $116.36 | **Measured** from the 578 observed conversions in the dataset | computed, not assumed |
| Attribution window | 14 days | Dataset design | fixed by data |

## Methodological choices

| Choice | Rationale |
| --- | --- |
| Primary outcome = conversion | It is the commercial event; `visit` is a leading indicator reported alongside |
| Treatment = any e-mail for the uplift models | Keeps a single binary treatment with 2:1 allocation; per-creative effects are reported separately |
| Model selection on validation PR-AUC | PR-AUC is the right metric at a 0.9% positive rate; ROC-AUC flatters weak models |
| Test set touched once | Prevents selection leakage into the reported metrics |
| Qini coefficient in conversions per customer | Avoids a normalised score whose scale depends on the effect size |
| No CLTV | Not computable without margin, retention and a longer horizon |

## What would change the recommendation

* A cost per e-mail above roughly $0.23 makes blanket mailing unprofitable at the observed average
  effect, while targeted sending stays profitable.
* A margin below roughly 25% at $0.10 cost per e-mail shrinks net contribution to near zero for
  blanket mailing.
* The sensitivity grid in `reports/tables/18_sensitivity_net.csv` gives the full surface.
