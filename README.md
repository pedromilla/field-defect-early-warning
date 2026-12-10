# [PROJECT_NAME] — [ONE_LINE_VALUE]

[![CI](https://github.com/[GITHUB_USER]/field-defect-early-warning/actions/workflows/ci.yml/badge.svg)](https://github.com/[GITHUB_USER]/field-defect-early-warning/actions/workflows/ci.yml)
![Python 3.11 | 3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-0E5A5C)
![License: MIT](https://img.shields.io/badge/license-MIT-A4521B)

*[Versión en español](README.es.md)*

![[GIF_ALT_TEXT]](reports/figures/demo.gif)

## TL;DR

- **Pain:** [BUSINESS_PAIN_IN_COST]
- **Model:** [MODEL_VS_BASELINE] — [RESULTADO_CLAVE_P01]
- **Decision:** [RECOMMENDED_DECISION]

## Live demo

- **App (Streamlit Community Cloud):** [DEMO_URL_P01]
- **Static backup (GitHub Pages):** https://[GITHUB_USER].github.io/field-defect-early-warning/

The app reads precomputed artifacts from `data/app/` and never trains. It may take a few
seconds to wake up after a period without traffic.

## Data and license

| Dataset | Source | License |
|---|---|---|
| [DATASET_NAME] | [DATASET_URL] | [DATASET_LICENSE] |

Raw data is not stored in git: `make data` downloads it and verifies its SHA256.
Details, checksums and data dictionary: [`data/README.md`](data/README.md).

## Approach

```mermaid
flowchart LR
    A[Raw data<br/>checksum verified] --> B[Data contract<br/>pandera]
    B --> C[Features<br/>past information only]
    C --> D[Model vs baseline<br/>leak-free validation]
    D --> E[Decision<br/>cost-based]
    E --> F[App<br/>precomputed artifacts]
```

## Results vs baseline

Every figure below is produced by `make evaluate`; none is typed by hand.

| Method | [METRIC_1] | [METRIC_2] | [METRIC_3] |
|---|---|---|---|
| Baseline: [BASELINE_NAME] | [VALUE] | [VALUE] | [VALUE] |
| [MODEL_NAME] | [VALUE] | [VALUE] | [VALUE] |

## Reproduce

```bash
make setup   # .venv + pinned dependencies
make all     # data -> features -> train -> evaluate
make app     # run the Streamlit app locally
make lint test
```

Python 3.11 or 3.12. Seeds are fixed in `src/fieldsignal/config.py`.

## Limitations, bias and ethics

- [LIMITATION_1]
- [BIAS_1]
- Model card: [`reports/model_card.md`](reports/model_card.md).

## Next steps

- [NEXT_STEP_1]

---

Code under the [MIT License](LICENSE) © [NOMBRE_APELLIDO]. Data keeps its original license.
