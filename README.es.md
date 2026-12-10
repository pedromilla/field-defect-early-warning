# [PROJECT_NAME] — [LINEA_DE_VALOR]

[![CI](https://github.com/[GITHUB_USER]/field-defect-early-warning/actions/workflows/ci.yml/badge.svg)](https://github.com/[GITHUB_USER]/field-defect-early-warning/actions/workflows/ci.yml)
![Python 3.11 | 3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-0E5A5C)
![Licencia: MIT](https://img.shields.io/badge/licencia-MIT-A4521B)

*[English version](README.md)*

![[TEXTO_ALT_GIF]](reports/figures/demo.gif)

## Resumen

- **Dolor:** [DOLOR_DE_NEGOCIO_EN_COSTO]
- **Modelo:** [MODELO_VS_BASELINE] — [RESULTADO_CLAVE_P01]
- **Decisión:** [DECISION_RECOMENDADA]

## Demo en vivo

- **App (Streamlit Community Cloud):** [DEMO_URL_P01]
- **Respaldo estático (GitHub Pages):** https://[GITHUB_USER].github.io/field-defect-early-warning/

La app lee artefactos precalculados de `data/app/` y nunca entrena. Puede tardar unos
segundos en despertar tras un período sin tráfico.

## Datos y licencia

| Conjunto | Fuente | Licencia |
|---|---|---|
| [NOMBRE_DATASET] | [URL_DATASET] | [LICENCIA_DATASET] |

Los datos crudos no se guardan en git: `make data` los descarga y verifica su SHA256.
Detalle, checksums y diccionario: [`data/README.md`](data/README.md).

## Enfoque

```mermaid
flowchart LR
    A[Datos crudos<br/>checksum verificado] --> B[Contrato de datos<br/>pandera]
    B --> C[Features<br/>solo información pasada]
    C --> D[Modelo vs baseline<br/>validación sin fuga]
    D --> E[Decisión<br/>basada en costo]
    E --> F[App<br/>artefactos precalculados]
```

## Resultados contra el baseline

Todas las cifras salen de `make evaluate`; ninguna se escribe a mano.

| Método | [METRICA_1] | [METRICA_2] | [METRICA_3] |
|---|---|---|---|
| Baseline: [NOMBRE_BASELINE] | [VALOR] | [VALOR] | [VALOR] |
| [NOMBRE_MODELO] | [VALOR] | [VALOR] | [VALOR] |

## Cómo reproducir

```bash
make setup   # .venv + dependencias fijadas
make all     # data -> features -> train -> evaluate
make app     # ejecuta la app Streamlit en local
make lint test
```

Python 3.11 o 3.12. Las semillas están fijas en `src/fieldsignal/config.py`.

## Limitaciones, sesgos y ética

- [LIMITACION_1]
- [SESGO_1]
- Model card: [`reports/model_card.md`](reports/model_card.md).

## Próximos pasos

- [PROXIMO_PASO_1]

---

Código bajo [licencia MIT](LICENSE) © [NOMBRE_APELLIDO]. Los datos conservan su licencia original.
