# Data

## Layout

| Folder | In git | Content |
|---|---|---|
| `raw/` | no | NHTSA files as downloaded, plus `manifest.json` (URL, SHA256, size, download time). |
| `interim/` | no | Text files extracted from the ZIPs (about 1.2 GB), read lazily; `embeddings/` cache. |
| `processed/` | no | `complaints.parquet` and `recalls.parquet`, after scope, typing and contracts. |
| `app/` | **yes** (< 5 MB total) | Precomputed artifacts the app reads. Larger files go to GitHub releases. |

`make data` (`python -m fieldsignal data`) builds `raw/`, `interim/` and `processed/` from scratch.

## Sources and licenses

| Dataset | Source | License | Files |
|---|---|---|---|
| NHTSA ODI vehicle safety complaints | <https://static.nhtsa.gov/odi/ffdd/cmpl/> (dictionary `CMPL.txt`) | U.S. government work, public domain | `COMPLAINTS_RECEIVED_2015-2019.zip`, `_2020-2024.zip`, `_2025-2026.zip` |
| NHTSA ODI recalls | <https://static.nhtsa.gov/odi/ffdd/rcl/> (dictionary `RCL.txt`) | U.S. government work, public domain | `FLAT_RCL_POST_2010.zip` |

The addresses listed in data.gov (`www-odi.nhtsa.dot.gov/downloads/...`) no longer resolve; the
files are served from `static.nhtsa.gov`. The single `FLAT_RCL.zip` no longer exists; recalls since
2010 are in `FLAT_RCL_POST_2010.zip`.

### Snapshot used in this repository

NHTSA refreshes these files daily, so a SHA256 cannot be pinned in the code. `make data` records the
snapshot it downloads in `raw/manifest.json` and reuses it while every checksum matches;
`ingest.run(refresh=True)` takes a new one. The results of this project come from:

| File | Bytes | SHA256 | Downloaded (UTC) |
|---|--:|---|---|
| `raw/CMPL.txt` | 9,982 | `84585b4ded99b0c45abc4a5dc86f85332ba0a6969d2d7d9b1247f10fc53e8f45` | 2026-12-10 |
| `raw/RCL.txt` | 3,053 | `3438cc7e4131efa401dfe6437dbe035607e092c129155dfb411d459d58802203` | 2026-12-10 |
| `raw/COMPLAINTS_RECEIVED_2015-2019.zip` | 81,303,022 | `96b39991816e9a53d3a8fa5577303dd44e218db16f3bb1cca60c59d0ad6344c1` | 2026-12-10 |
| `raw/COMPLAINTS_RECEIVED_2020-2024.zip` | 75,875,597 | `1bf605b165e33dc0da2e98b64ca9b0292ef2a1e20eb693d7b717f5f5398694d4` | 2026-12-10 |
| `raw/COMPLAINTS_RECEIVED_2025-2026.zip` | 46,253,751 | `25c58afbd0bd3b71307026075fc24d3e5b15b01c21eecd3b02c5996a67ea5c99` | 2026-12-10 |
| `raw/FLAT_RCL_POST_2010.zip` | 15,165,100 | `96feae82c913f076fd34754c21df2170d05429e7035ed8240106c097b1ba6eb3` | 2026-12-10 |

A later download will hold more recent complaints and recalls, and NHTSA may revise past records,
so counts can differ slightly from the ones reported here.

### Model

| Model | Source | License | Use |
|---|---|---|---|
| `sentence-transformers/all-MiniLM-L6-v2`, revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` | <https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2> | Apache 2.0 | Sentence embeddings of the cleaned narratives (CPU, 128 word pieces). |

## Attribution

Complaint and recall data: U.S. Department of Transportation, National Highway Traffic Safety
Administration, Office of Defects Investigation (ODI). Complaints are unverified reports from the
public; a complaint or a group of complaints does not establish that a defect exists.

## Scope

Kept to make the project light and comparable over time (`fieldsignal.ingest.Scope`):

- **Vehicles only:** complaints with product type `V` and recalls with type `V` (no tires,
  equipment or child seats).
- **Since 2015:** complaints received by NHTSA (`LDATE`) and recall reports received (`RCDATE`)
  from 2015-01-01.
- **Model years 2010 and later;** model year 9999 (unknown) is dropped.

Snapshot above, after scope: **872,743 complaints** received from 2015-01-01 to 2026-12-07, model
years 2010–2027, 493 makes; **184,665 recall records** (one per campaign, make, model, year and
component) in **10,406 campaigns**, reports received from 2015-01-05 to 2026-12-04.

## Privacy

The complaint file has personal fields: consumer city, partial VIN, dealer name, telephone, city
and ZIP, and (since April 2026) the vehicle operator's name. They are never selected, so they never
reach `processed/`. The consumer and incident states are dropped too.

The narrative (`description`) is redacted before it is written (`src/fieldsignal/pii.py`):
whitespace is collapsed, then regular expressions replace personal data with a placeholder. A fast
Polars prefilter, tested to be a superset of each rule, picks the rows each rule rewrites. Snapshot
above, 872,743 narratives:

| Rule | Replaced by | Narratives | Matches |
|---|---|--:|--:|
| E-mail address | `[email]` | 278 | 303 |
| URL | `[url]` | 6,180 | 8,306 |
| Code after the word VIN | `VIN [vin]` | 48 | 48 |
| 17-character VIN | `[vin]` | 242 | 265 |
| Case, claim or reference number (5+ digits) | `CASE NUMBER: [case]` | 4,868 | 5,068 |
| Digit run of 12–19 digits (cards, accounts) | `[number]` | 117 | 140 |
| Phone number | `[phone]` | 23,239 | 24,957 |
| Street address (number, 1–3 words, street suffix) | `[address]` | 26,747 | 28,007 |
| Name after a title (Mr., Mrs., Ms., Dr.) | `[name]` | 590 | 767 |
| NHTSA analyst initials (`*TR`) | removed | 46,271 | 69,011 |

In total 85,459 narratives (9.8 %) had at least one replacement (`pii_redactions` > 0). The data
contract rejects any narrative that still contains an e-mail address, a URL, a formatted phone
number or a 12–19 digit run. NHTSA's own redactions (`XXX`) are kept.

**Limits.** Names without a title, nicknames and free-form places are not detected (no NER model),
so the project never republishes full narratives: the app shows excerpts of at most 200 characters
(`pii.excerpt`), cut at a word boundary and never inside a placeholder. Phone numbers of businesses
(dealers, manufacturers) are redacted too, because a rule cannot tell them apart.

## Data dictionary

`processed/complaints.parquet`: one row per complaint and component (an ODI number can repeat for
several components).

| Column | Type | Unit | Source | Description |
|---|---|---|---|---|
| `complaint_id` | str | — | `CMPLID` | NHTSA's unique sequence number (unique in the table). |
| `odi_number` | str | — | `ODINO` | NHTSA reference number; repeats for several components. |
| `manufacturer` | str | — | `MFR_NAME` | Manufacturer name. |
| `make`, `model` | str | — | `MAKETXT`, `MODELTXT` | Vehicle make and model. |
| `model_year` | int | year | `YEARTXT` | 2010 or later. |
| `component` | str | — | `COMPDESC` | Component, hierarchical with `:` (for example `ENGINE:COOLING`). |
| `fail_date` | date | — | `FAILDATE` | Incident date; null when before the year preceding the model year or after `received_date` (1,665 rows, typing errors such as year 0201). |
| `received_date` | date | — | `LDATE` | Date NHTSA received the complaint. |
| `miles` | int | miles | `MILES` | Mileage at failure; null when blank (55 % of rows). |
| `crash`, `fire` | bool | — | `CRASH`, `FIRE` | Vehicle involved in a crash or fire. |
| `injured`, `deaths` | int | persons | `INJURED`, `DEATHS` | Persons injured and killed. |
| `medical_attention`, `towed`, `police_report` | bool | — | `MEDICAL_ATTN`, `VEHICLES_TOWED_YN`, `POLICE_RPT_YN` | Yes/no answers; null when blank. |
| `complaint_type` | str | — | `CMPL_TYPE` | Source code (for example `IVOQ`, NHTSA web site). |
| `product_type` | str | — | `PROD_TYPE` | Always `V`. |
| `description` | str | characters | `CDESCR` | Free text, up to 2,048 characters, redacted (see Privacy); null in 4 rows. |
| `pii_redactions` | int | count | — | Replacements made in `description` by the redaction rules. |

`processed/recalls.parquet`: one row per campaign, make, model, model year and component.

| Column | Type | Unit | Source | Description |
|---|---|---|---|---|
| `record_id` | str | — | `RECORD_ID` | Unique record number. |
| `campaign_number` | str | — | `CAMPNO` | NHTSA recall number (`YYV…`). |
| `manufacturer`, `make`, `model` | str | — | `MFGNAME`, `MAKETXT`, `MODELTXT` | Filing manufacturer, make and model. |
| `model_year` | int | year | `YEARTXT` | 2010 or later. |
| `component` | str | — | `COMPNAME` | Recalled component, hierarchical with `:`. |
| `recall_type` | str | — | `RCLTYPECD` | Always `V`. |
| `report_received_date` | date | — | `RCDATE` | Part 573 defect report received by NHTSA. |
| `owner_notification_date` | date | — | `ODATE` | Owners notified. |
| `mfg_begin_date`, `mfg_end_date` | date | — | `BGMAN`, `ENDMAN` | Manufacturing period, when given (31 % of records). |
| `potentially_affected` | int | units | `POTAFF` | Units potentially affected. |
| `influenced_by` | str | — | `INFLUENCED_BY` | Who initiated it (`MFR`, `ODI`, `OVSC`). |
| `defect_summary`, `consequence_summary` | str | — | `DESC_DEFECT`, `CONEQUENCE_DEFECT` | Public summaries written by the manufacturer. |
| `do_not_drive`, `park_outside` | bool | — | `DO_NOT_DRIVE`, `PARK_OUTSIDE` | Consumer advisories (source values `Yes`/`No`). |

Contracts live in `src/fieldsignal/schemas.py` (pandera on Polars): unique ids, scope bounds, types,
a failure date never after the date received, and no personal data left in `description`.

### Failure modes (topics)

`make features` (`src/fieldsignal/topics.py`) groups narratives into failure modes; summary in
[`reports/topics.md`](../reports/topics.md). Encoding all narratives with MiniLM would take 7 to 12
hours on the reference laptop (about 14–25 texts per second on CPU), so:

1. A random sample of 40,000 narratives, stratified by year of receipt, is cleaned (form
   sentences such as "THE CONTACT OWNS A …" removed), embedded and cached in `interim/embeddings/`.
2. BERTopic (UMAP 5D + HDBSCAN, seed 42) finds 40 topics in the sample
   (34.9% of it without a clear failure mode). Topics where most
   narratives are about recall-remedy delays or point to an attached document are flagged as
   administrative: 37 failure modes remain.
3. A TF-IDF + logistic regression classifier trained on the sample's labels assigns every
   complaint; on a held-out 5,208 sample narratives it agrees with BERTopic
   84.4% of the time (macro F1 0.818).
   75.8% of the 872,743 complaints get a topic.

Topics and NHTSA's component field share information but are not the same partition
(normalized mutual information 0.346): a failure mode such as "death wobble"
spans the steering and suspension components.

`processed/topics.parquet`: one row per topic from `make features`.

| Column | Type | Unit | Description |
|---|---|---|---|
| `topic` | int | — | Topic id; -1 is "no clear failure mode" (BERTopic outliers). |
| `label` | str | — | Top four c-TF-IDF words, without make or model names. |
| `words` | str | — | Top ten words. |
| `sample_size` | int | narratives | Sample narratives in the topic. |
| `dominant_system`, `system_share` | str, float | —, share | Most frequent NHTSA top-level component in the topic and its share. |
| `admin_share` | float | share | Sample narratives matching an administrative pattern. |
| `failure_mode` | bool | — | False for the outlier topic (-1) and administrative topics. |

`processed/complaint_topics.parquet`: one row per complaint (`complaint_id`), with `topic` (int,
-1 when the classifier's probability is below 0.35 or the cleaned text has fewer than 5 words) and
`topic_probability` (float).

`processed/topic_map.parquet`: the embedded sample with UMAP coordinates `x`, `y` (unitless) and
the BERTopic `topic`, for the failure-mode map.

### Early-warning signals

`make train` (`src/fieldsignal/alerts.py`), summary in [`reports/alerts.md`](../reports/alerts.md):

- **Cell:** make, model, model year and NHTSA system family. NHTSA renamed components over
  time and both names appear in complaints and recalls ("SERVICE BRAKES, HYDRAULIC" and
  "SERVICE BRAKES", "ENGINE AND ENGINE COOLING" and "ENGINE", …), so each family merges them
  (`alerts.SYSTEM_FAMILIES`). Families that are not components (`UNKNOWN OR OTHER`, `NONE`, …)
  feed the vehicle totals but are not monitored: 73,854 cells.
- **Panel:** every month from the sales start (September of model year − 1, or the first
  complaint if earlier) to 2026-11, the last complete month of the snapshot; months
  without complaints count as 0. Complaints are dated by receipt (when NHTSA knows them).
- **Expected count:** Poisson GLM refitted each January on the previous 36 months, scored on the
  year ahead from 2017-01. Features use only earlier months: the cell's own complaints
  3 to 15 months back (a 3-month guard so an emerging defect does not raise its own baseline),
  the same vehicle's other systems and the system's national total in the last 12 months, all
  complaints in the last 3 months, vehicle age bins and month of the year. Out of sample its mean
  Poisson deviance is 19% to 28% lower than the cell's own past mean each
  year; yearly expected / observed totals range from 0.78 to 1.44
  (2020, the pandemic drop, is the worst).
- **Alarm:** residuals standardized with a negative binomial variance (overdispersion α from
  0.8 to 1.4 by year, so a Poisson variance would over-alarm), floored
  at one complaint, and a one-sided CUSUM with k = 0.5 and h = 5, fixed before looking at
  recalls: 3,486 cells (4.7%) alarm at least once.
- **Limitation:** features look only at the past, so a new vehicle with many complaints about
  everything can alarm in several systems in its first months.
- **Weibull:** for 2,120 cells with 30 or more mileages, shape β of the
  mileage at failure (MLE, location 0, 95 % interval from Var(ln β) ≈ 0.608 / n): early-life when
  the interval is below 1 (244 cells), wear-out when above
  (1,411). Complaints report only failures (no surviving
  vehicles, no censoring), so β describes the failure-mileage distribution, not the fleet's
  hazard.

`processed/cell_months.parquet`: one row per monitored cell and month.

| Column | Type | Unit | Description |
|---|---|---|---|
| `make`, `model`, `model_year`, `system` | str, str, int, str | — | Cell. |
| `month` | date | month | First day of the month of receipt. |
| `y` | int | complaints | Complaint rows received that month (a complaint can name several systems). |
| `mu` | float | complaints | Expected count from the GLM. |
| `alpha` | float | — | Overdispersion of that year's fit. |
| `residual` | float | SD | (y − mu) / max(1, sqrt(mu + α mu²)). |
| `cusum` | float | SD | One-sided CUSUM of the residuals (k = 0.5). |
| `alarm` | bool | — | `cusum` > 5. |
| `volume3` | int | complaints | Baseline score: complaints in the last 3 months (this one included). |
| `zscore` | float | SD | Baseline score: (y − mean) / max(1, SD) of the previous 12 months. |

`processed/alerts.parquet`: one row per alarmed cell with `first_alarm` (date), `alarm_months`
(int) and `peak_cusum` (float). `processed/weibull.parquet`: one row per cell with `n`, `beta`,
`beta_lo`, `beta_hi`, `eta_miles` (Weibull scale, miles) and `pattern`.

### Backtest against recalls

`make evaluate` (`src/fieldsignal/backtest.py`), full table in
[`reports/backtest.md`](../reports/backtest.md):

- **Linkage:** a cell's recall date is the first Part 573 report received for its make, model,
  model year and system family. Of 54,334 recalled cells,
  23.4% have complaints; the rest (mostly trailers, motorhomes and
  equipment) cannot be anticipated from complaints at all.
- **No look-ahead:** a cell is scored only before its recall month, so complaints prompted by
  a recall notice never count; the label of month t is "recall reported in t+1 to t+6"; the
  LightGBM model of each year is trained only on months whose labels were known in January.
- **Test:** 2022-01 to 2026-05, 3,055,353 cell-months, base
  rate 0.85%. With 25 cells reviewed a month, precision is
  12.8% for LightGBM, 7.8%
  for the volume baseline, 7.7% for the z-score and
  5.0% for the CUSUM ranking. LightGBM minus volume:
  +5.0% (+1.6% to +8.2%, paired bootstrap over
  months).
- **Severity:** a cell's severity is its share of complaints with a crash, fire, injury or
  death, shrunk toward the national share before the test period (10
  pseudo-complaints). Ranking by P × severity puts the potentially most harmful cells first, but
  it does not find more severe recalls (fire, do not drive, park outside) than P alone.

`processed/backtest_scores.parquet`: test cell-months with `label`, `label_severe` and the
score of each method. `processed/priority_latest.parquet`: the last month's cells ranked by
`priority` with `probability`, `severity` and `drivers` (top three SHAP features).

## Synthetic data and assumptions

- No synthetic data in this project so far.
- `app/demo.parquet` is the template's seeded demo table; the app is replaced in step 4.6.
