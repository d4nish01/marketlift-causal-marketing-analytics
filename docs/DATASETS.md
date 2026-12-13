# Dataset verification

Both datasets named in the brief were checked for availability, licensing, schema, treatment
assignment and outcome definition before implementation. This file records what was verified, when,
and what that means for the project.

## Primary dataset: Hillstrom MineThatData e-mail experiment

| Item | Detail |
| --- | --- |
| Source used | `http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv` |
| Referenced tutorial | `https://www.uplift-modeling.com/en/latest/tutorials/hillstrom-email-data-analysis.html` (scikit-uplift documentation) |
| Retrieved | 14 December 2026, HTTP 200, 3,964,977 bytes |
| Checksum | MD5 `0af45f3c7ee495ed5654b398b1aab809`, enforced at ingestion |
| Rows | 64,000 customers, 12 columns, no missing values |
| Treatment assignment | `segment` in {`Mens E-Mail`, `Womens E-Mail`, `No E-Mail`}, approximately 1:1:1 |
| Outcome definitions | `visit` and `conversion` are binary events within the two weeks after the campaign; `spend` is the amount spent in that window |
| Licensing | Released publicly by Kevin Hillstrom for the MineThatData analytics challenge as a teaching dataset. No formal licence file is distributed with the CSV; it is used here for non-commercial analysis with attribution. |
| Verified in code | `src/marketlift/data/validate.py`: schema, row count, arm balance, outcome consistency, covariate balance, randomisation independence |

This dataset is the basis of every reported result.

## Secondary dataset: Criteo Uplift Prediction

| Item | Detail |
| --- | --- |
| URL in the brief | `https://ailab.criteo.com/criteo-uplift-prediction-dataset/` |
| Status at check | Did not resolve on 14 December 2026 (request returned a source-unavailable error) |
| Accessible mirror | `https://huggingface.co/datasets/criteo/criteo-uplift` (checked 14 December 2026) |
| Licence | CC BY-NC-SA 4.0 - **non-commercial**, share-alike |
| Size | 13,979,592 rows (per the dataset paper, arXiv:2111.10106) |
| Schema | 12 anonymised numeric features `f0`-`f11` (standardised, float), plus `treatment` (0/1), `exposure` (0/1), `visit` (0/1), `conversion` (0/1) |
| Treatment definition | Randomised assignment to a retargeting campaign; `exposure` marks whether the user was actually exposed to an impression |
| Outcome definition | `visit` and `conversion` in the campaign window |
| Known data characteristic | Treatment is not balanced (roughly 85% treated), and exposure is a post-treatment variable that must not be used as a feature |

### Why it is not executed here

1. **Runtime.** The reference environment is a single-core container. Fitting five learners plus
   nuisance models on 13.9M rows would take hours and would produce a run that cannot be re-executed
   by a reviewer, which defeats the reproducibility standard the rest of the project holds to.
2. **Licence.** CC BY-NC-SA 4.0 is non-commercial and share-alike; shipping derived artefacts needs
   care, and the primary analysis does not require it.
3. **Marginal information.** The Hillstrom experiment already provides a clean randomised design with
   the same estimands. Criteo adds scale, not a different question.

### What a Criteo extension would need

* A machine with enough memory to hold the CSV (several GB) or a streaming/chunked ingestion path.
* `exposure` handled explicitly: either as a secondary estimand (effect of exposure among the exposed,
  with its own confounding caveat) or excluded from the feature set.
* Treatment-probability-aware policy evaluation, since assignment is roughly 85/15 rather than balanced.
* The same evaluation contract: held-out randomised data, Qini, AUUC, uplift@k, IPW policy value.

No Criteo numbers appear anywhere in this project. The pipeline is dataset-agnostic in structure, but
claiming results from a run that did not happen would break the project's central rule.
