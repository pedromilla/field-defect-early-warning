# Model card — [PROJECT_NAME]

## Intended use

- **User:** [INTENDED_USER]
- **Decision supported:** [DECISION]
- **Out of scope:** [OUT_OF_SCOPE_USES]

## Data

- **Sources:** see [`data/README.md`](../data/README.md) (licenses and checksums).
- **Period and coverage:** [PERIOD_AND_COVERAGE]
- **Synthetic components:** [SYNTHETIC_COMPONENTS_OR_NONE]

## Evaluation

- **Validation scheme:** [TEMPORAL_SPLIT_OR_ROLLING_ORIGIN_OR_GROUPED_FOLDS] — features use past
  information only.
- **Baseline:** [BASELINE]

| Method | [METRIC_1] | [METRIC_2] |
|---|---|---|
| Baseline | [VALUE] | [VALUE] |
| [MODEL] | [VALUE] | [VALUE] |

Produced by `make evaluate`. If the model does not beat the baseline, this card says so.

## Limitations

- [LIMITATION_1]

## Bias and fairness

- [BIAS_1]

## Ethical considerations

- [ETHICS_1]

## Reproducibility

`make setup && make all` with Python 3.11 or 3.12, pinned dependencies and fixed seeds.
