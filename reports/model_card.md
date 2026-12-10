# Model card — FieldSignal

*[Versión en español](model_card.es.md)*

Early warning of field defects from NHTSA complaints. Three components: failure-mode topics
from the narratives (MiniLM + BERTopic), excess-complaint alerts per make, model, model year and
system (Poisson GLM + CUSUM), and a LightGBM probability of a recall within 6 months that ranks
the cells a quality team should review first, optionally weighted by severity.

## Intended use

- **User:** a field-quality or warranty engineer, or a safety analyst.
- **Decision supported:** which make-model-year-system combinations to review first each month,
  given the team's capacity (for example 25 a month).
- **Out of scope:** declaring that a defect exists, judging manufacturers, legal or regulatory
  decisions, and any use on individuals. Rankings are a triage aid reviewed by engineers.

## Data

- **Sources:** NHTSA ODI complaints and recalls, public domain; see
  [`data/README.md`](../data/README.md) for checksums, scope and dictionary.
- **Scope:** vehicles, received since 2015, model years 2010 and later; snapshot of 2026-12-10.
- **Privacy:** personal fields are never read; narratives are redacted by regex before any
  use; the app shows excerpts of at most 200 characters.
- **Model:** `sentence-transformers/all-MiniLM-L6-v2` (Apache 2.0) at a pinned revision.

## Evaluation

- **Validation scheme:** temporal. The GLM is refitted every January on the previous 36 months
  with past-only features; LightGBM is refitted every January on months whose 6-month labels
  were already known; a cell is scored only before its first recall, so complaints prompted by
  a recall never count. Test months 2022-01 to 2026-05, the same for every method.
- **Baselines:** complaints in the last 3 months and a z-score against the previous 12 months.
- **Topics:** a TF-IDF assigner reproduces BERTopic's labels on held-out sample narratives; see
  [`topics.md`](topics.md).

<!-- results:tables:start -->
### Backtest against recalls

Test months 2022-01 to 2026-05; a combination counts only before its recall; label: recall in the next 6 months; 3,691 recalls evaluated (751 severe: fire, do not drive or park outside).

| Method | Precision@25 | Severe@25 | Recalls detected | Median lead |
|---|--:|--:|--:|--:|
| LightGBM P(recall within 6 months) | 12.8% | 3.8% | 68 (1.8%) | 5 months |
| Baseline: complaints in the last 3 months | 7.8% | 0.0% | 46 (1.2%) | 6 months |
| Baseline: z-score vs the previous 12 months | 7.7% | 0.5% | 108 (2.9%) | 4 months |
| CUSUM on GLM residuals | 5.0% | 0.0% | 15 (0.4%) | 9 months |
| Priority = P x severity | 9.4% | 2.6% | 57 (1.5%) | 6 months |

Precision by review capacity:

| Method | k = 10 | k = 25 | k = 50 |
|---|--:|--:|--:|
| LightGBM P(recall within 6 months) | 15.8% | 12.8% | 11.4% |
| Baseline: complaints in the last 3 months | 10.0% | 7.8% | 6.4% |
| Baseline: z-score vs the previous 12 months | 8.1% | 7.7% | 6.8% |
| CUSUM on GLM residuals | 5.1% | 5.0% | 3.8% |
| Priority = P x severity | 6.8% | 9.4% | 8.6% |

Paired differences by month (95% bootstrap CI):

- LightGBM P(recall within 6 months) minus Baseline: complaints in the last 3 months: +5.0 pp (+1.6 pp to +8.2 pp).
- CUSUM on GLM residuals minus Baseline: complaints in the last 3 months: −2.8 pp (−4.8 pp to −1.1 pp).
- Priority = P x severity minus LightGBM P(recall within 6 months): −3.3 pp (−5.0 pp to −1.7 pp).
- Random base rate: 0.85%.
<!-- results:tables:end -->

Produced by `make evaluate` ([`src/fieldsignal/docs.py`](../src/fieldsignal/docs.py)). CUSUM
alerts rank worse than the volume baseline: once a cell's excess accumulates, the alert lasts
for months, so the ranking fills with old signals. LightGBM's largest SHAP contributions come
from vehicle age and system, then from complaint volume and earlier recalls of the same vehicle
and make: recalls depend on structural factors as much as on complaint surges.

## Limitations

- Only 23% of recalled combinations had complaints; recalls of trailers, motorhomes and
  equipment, and manufacturer-initiated recalls without public complaints, cannot be anticipated.
- Precision is modest in absolute terms (one recall in about eight reviewed combinations) even if
  it is about 15 times the base rate.
- Complaint volume depends on fleet size, media attention and owners; there is no exposure
  (vehicles in service) in the data.
- Mileage comes from failures only (no censoring), so the Weibull shape is a diagnostic.
- One snapshot of data that NHTSA keeps revising.

## Bias and fairness

- No individual is scored. Popular vehicles and makes whose owners complain online more often
  get more attention; rankings name makes and models because investigations are organized that
  way, not because a defect is established.
- Topic labels exclude make, model, manufacturer and supplier names.

## Ethical considerations

- A visible disclaimer states that complaints are unverified and that no defect is claimed.
- Excerpts are limited to 200 characters after redaction; full narratives are never republished.
- Severity weighting (crash, fire, injury, death) puts potential harm first; it is a choice for
  the team, not a better predictor.

## Reproducibility

`make setup && make all` with Python 3.11 or 3.12, pinned dependencies and fixed seeds; the first
`make features` embeds 40,000 narratives on CPU (hours), later runs use the cache.
