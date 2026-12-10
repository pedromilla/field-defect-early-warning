# Data

## Layout

| Folder | In git | Content |
|---|---|---|
| `raw/` | no | NHTSA files as downloaded, plus `manifest.json` (URL, SHA256, size, download time). |
| `interim/` | no | Text files extracted from the ZIPs (about 1.2 GB), read lazily. |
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
reach `processed/`. The consumer and incident states are dropped too. The free-text description
(`description`) can still contain personal data; step 4.2 filters it before any excerpt is shown,
and the project never republishes full narratives (excerpts of at most 200 characters).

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
| `description` | str | characters | `CDESCR` | Free text, up to 2,048 characters. Not filtered yet (step 4.2). |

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
and a failure date never after the date received.

## Synthetic data and assumptions

- No synthetic data in this project so far.
- `app/demo.parquet` is the template's seeded demo table; the app is replaced in step 4.6.
