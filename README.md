# FieldSignal — early warning of field defects from NHTSA complaints

[![CI](https://github.com/pedromilla/field-defect-early-warning/actions/workflows/ci.yml/badge.svg)](https://github.com/pedromilla/field-defect-early-warning/actions/workflows/ci.yml)
![Python 3.11 | 3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-0E5A5C)
![License: MIT](https://img.shields.io/badge/license-MIT-A4521B)

*[Versión en español](README.es.md)*

> **Disclaimer.** Historical demonstration analysis of public NHTSA data. A complaint is an
> unverified report from the public: many complaints do not prove that a defect exists, and this
> project **does not claim that any make or model has a defect**. Text excerpts are at most 200
> characters and filtered for personal data.

![Animated demo: the app ranks this month's make-model-year-system combinations and shows their excess of complaints month by month, a cell's monthly complaints against its expected band with alerts and the recall, the failure-mode map and the lead time of detected recalls.](reports/figures/demo.gif)

## TL;DR

<!-- results:tldr:start -->
- **Pain:** a defect is confirmed months after the first complaints, and a quality team can review only a few of the 73,854 make-model-year-system combinations with complaints.
- **Model:** excess-complaint alerts (GLM + CUSUM) and a LightGBM P(recall within 6 months), tested against real recalls from 2022-01 to 2026-05 without look-ahead. Reviewing 25 combinations a month, 12.8% had a recall within 6 months, vs 7.8% for the volume baseline (+5.0 pp, 95% CI +1.6 pp to +8.2 pp) and 0.85% at random.
- **Decision:** rank with the model's probability (or P x severity when potential harm matters more) and use CUSUM alerts as context, not for ranking: they do worse than volume. 37 failure modes found in the text explain what drivers complain about.
<!-- results:tldr:end -->

## In plain words

<!-- results:plain:start -->
**The problem.** A defect in a vehicle is usually confirmed months after the first complaints. NHTSA receives hundreds of thousands of complaints, and a team can only look into a few combinations a month.

**The usual method** is to look at the ones with the most complaints, or the ones that jump against their own past.

**What FieldSignal does.** It estimates how many complaints would be normal for each combination (from its history, the vehicle's age and its other complaints), flags those that go beyond, and estimates the probability of a recall in the next 6 months.

**Result on real data (2022-01 to 2026-05).** If the team reviews 25 combinations a month, with the model's probability **12.8%** of them had a recall in the next 6 months, vs 7.8% for the best usual method and 0.85% at random. Excess-complaint alerts alone (5.0%) do not rank better than the usual method. And 23.4% of the recalled combinations had complaints: the rest (trailers, motorhomes, equipment) cannot be anticipated from complaints.
<!-- results:plain:end -->

## Live demo

- **App (Streamlit Community Cloud):** https://fieldsignal.streamlit.app/
- **Static backup (Quarto report on GitHub Pages):**
  https://pedromilla.github.io/field-defect-early-warning/

Both read precomputed results from `data/app/` and never train. The interface is in Spanish.
Deployment steps (in Spanish): [`docs/deploy.md`](docs/deploy.md).

### Using the demo (5 minutes, no expertise needed)

1. Read the **«Guía rápida»** (quick guide) at the top: the problem, why the approach pays off
   and the key words.
2. **1. Qué revisar este mes** (what to review this month): set the review capacity; the table
   ranks combinations by priority and says what drove each one.
3. **2. Buscar un vehículo** (find a vehicle): pick make, model, year and system to see its
   monthly complaints against the expected band, its alerts and its recall.
4. **3. Mapa de modos de falla** (failure-mode map, by text similarity, not geographic):
   hover over the dots to read short, redacted excerpts grouped by failure mode.
5. **4–5. Anticipation and results:** how long before each recall the signal appeared, and how
   each method compares with the usual ones.

Each section opens with its conclusion in one sentence. Next to each chart, «Cómo leerlo» (how
to read it) sums it up in three points and «Más detalle» (more detail) explains it in full.

## Data and license

| Source | License | Use |
|---|---|---|
| NHTSA ODI vehicle safety complaints (`static.nhtsa.gov/odi/ffdd/cmpl/`) | U.S. government work, public domain | Monthly counts, severity, narratives |
| NHTSA ODI recalls (`static.nhtsa.gov/odi/ffdd/rcl/`) | U.S. government work, public domain | Labels for the backtest |
| `sentence-transformers/all-MiniLM-L6-v2` | Apache 2.0 | Narrative embeddings |

Scope: vehicles, complaints and recall reports received since 2015, model years 2010 and later
(snapshot of 2026-12-10). Personal fields (city, VIN, dealer, operator name) are never read and
narratives are redacted before any use. Sources, checksums, scope and dictionary:
[`data/README.md`](data/README.md). Data: U.S. DOT, NHTSA, Office of Defects Investigation.

## Approach

```mermaid
flowchart LR
  A[NHTSA complaints<br/>and recalls] --> B[Scope, typing,<br/>PII redaction]
  B --> C[Failure modes<br/>MiniLM + BERTopic]
  B --> D[Monthly panel per<br/>make-model-year-system]
  D --> E[Expected count<br/>Poisson GLM, past only]
  E --> F[CUSUM alerts]
  D --> G[LightGBM P recall<br/>within 6 months]
  F --> G
  G --> H[Priority = P x severity<br/>top k per month]
  H --> I[Backtest vs recalls<br/>and baselines]
```

1. **Ingestion and privacy** (`ingest.py`, `pii.py`): lazy Polars reading, contracts, and regex
   redaction of e-mails, phones, VINs, case numbers, addresses and titled names.
2. **Failure modes** (`embed.py`, `topics.py`): BERTopic on a 40,000-narrative sample embedded
   with MiniLM on CPU; a TF-IDF classifier assigns every complaint.
3. **Alerts** (`alerts.py`): expected complaints per cell from a Poisson GLM refitted every
   January with past-only features, negative binomial residuals and a one-sided CUSUM; Weibull
   shape of mileage at failure.
4. **Backtest and priority** (`backtest.py`): each method ranks the cells every month; a cell
   counts only before its first recall; LightGBM is refitted every January on labels already
   known; SHAP explains each ranking.

## Results vs baseline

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

Full reports: [`reports/backtest.md`](reports/backtest.md),
[`reports/alerts.md`](reports/alerts.md), [`reports/topics.md`](reports/topics.md) and the
[model card](reports/model_card.md).

## Reproduce

```bash
make setup     # Python 3.11/3.12; EXTRAS=pipeline,dev skips torch/BERTopic (CI)
make data      # download the NHTSA snapshot (~210 MB) and build processed tables
make features  # failure-mode topics (the first run embeds 40,000 narratives on CPU: hours)
make train     # monthly panel, GLM, CUSUM, Weibull
make evaluate  # backtest, LightGBM, app tables, generated docs
make app       # Streamlit app on data/app/
make test lint
```

`make all` runs data, features, train and evaluate. Seeds are fixed (42). NHTSA refreshes the
files daily, so a later snapshot gives slightly different counts.

## Limitations, bias and ethics

- **Complaints are not defects.** They are unverified, self-selected reports; volume reflects
  fleet size, media attention and owner demographics as much as defects.
- **Most recalls cannot be anticipated from complaints:** only 23% of recalled
  make-model-year-system combinations had any complaint; manufacturers start many recalls
  without a public complaint signal.
- **Modest precision:** even the best method finds a recall in about one of eight reviewed
  combinations; it is a triage aid for engineers, not a verdict.
- **Brands:** rankings name makes and models because that is how investigations are organized;
  they describe complaint patterns, not established defects. Topic labels avoid brand names.
- **Privacy:** narratives are redacted by rules (no NER model), so the project never republishes
  full narratives.
- **Severity weighting** is a business choice: it does not improve recall precision.

## Applying it in Chile and Latin America

The idea carries over; the data change. In Chile, SERNAC publishes vehicle recalls as safety
alerts (labels to evaluate against) but no open download of complaints was found, so the first
users would be importers, distributors and fleets with their own warranty claims and repair
orders. Chile adds what NHTSA lacks, vehicles in circulation (INE, ANAC), so rates can replace
counts. Adaptations: privacy rules for RUT and Chilean plates, a multilingual text model,
pooling sparse models, and US alerts for the same global model as an early signal. Proposal,
sources and roadmap (in Spanish): [`docs/chile_latam.md`](docs/chile_latam.md).

## Next steps

- Monthly refresh with GitHub Actions (new snapshot, alerts and rankings).
- Calibrated probabilities and capacity planning by week.
- NER-based redaction and topic labels reviewed by an engineer (or a small LLM measured with
  kappa).

Code under the [MIT License](LICENSE) © Pedro Milla. Data keeps its original license.
