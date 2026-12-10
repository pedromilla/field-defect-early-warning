# Despliegue, figuras y GIF de la demo

Pasos manuales una vez que el repositorio está en GitHub. La app nunca entrena: lee `data/app/`
(unos 2 MB, escritos por `make evaluate`). La interfaz está en español.

## 1. Streamlit Community Cloud (app en vivo)

1. Entra a <https://share.streamlit.io> con la cuenta de GitHub dueña del repositorio.
2. **Create app** → **Deploy a public app from GitHub**:
   - Repository: `[GITHUB_USER]/field-defect-early-warning`, branch `main`.
   - Main file path: `app/streamlit_app.py`.
   - App URL: un subdominio corto, por ejemplo `fieldsignal`.
   - **Advanced settings** → Python **3.12**. No se necesitan secretos.
3. **Deploy.** La instalación usa `requirements.txt` (numpy, pandas, pyarrow, pandera, plotly,
   polars, streamlit y el propio paquete con `-e .`); el tema sale de `.streamlit/config.toml`.
4. Revisa que se vean el aviso y las cinco secciones, y copia la URL en `DEMO_URL_P01` del
   `profile.yaml` del espacio de trabajo.

Cada push a `main` vuelve a desplegar la app. Si pasa un tiempo sin visitas, la app se duerme y
despierta con la siguiente; el reporte estático de abajo es el respaldo.

## 2. GitHub Pages (respaldo estático con Quarto)

1. En el repositorio: **Settings** → **Pages** → **Build and deployment** → Source:
   **GitHub Actions**. Con `gh`:
   `gh api -X POST repos/[GITHUB_USER]/field-defect-early-warning/pages -f build_type=workflow`.
2. **Actions** → **Pages (static Quarto report)** → **Run workflow**. También corre solo en cada
   push a `main` que cambie `data/app/`, el paquete o el script del reporte.
3. Abre `https://[GITHUB_USER].github.io/field-defect-early-warning/`.

Para probarlo en local: `python scripts/build_report.py`, luego `quarto render report` y abre
`report/_site/index.html` con un servidor local (`python -m http.server -d report/_site`).

## 3. Figuras para el README y el portafolio

`make figures` exporta cuatro gráficos de la app a `reports/figures/*.png`, sin nombres de
marcas, con el mismo código de la app (`src/fieldsignal/charts.py`). Necesita kaleido (incluido
en `make setup`) y Chrome o Chromium. Para copiarlas también al sitio:

```bash
.venv/Scripts/python -m fieldsignal.figures --copy-to ../portfolio-site/proyectos/img/fieldsignal
```

## 4. GIF de la demo (`reports/figures/demo.gif`)

Graba unos 20 segundos de la app local (`make app`) en una ventana de 1280 x 720 con un grabador
de pantalla como ScreenToGif. Secuencia sugerida:

1. Arriba: el aviso y la guía rápida (2 s).
2. **1. Qué revisar este mes:** mueve la capacidad de 25 a 10 y vuelve.
3. **2. Buscar un vehículo:** elige una combinación con recall; se ven las alertas antes de la
   línea del recall.
4. **3. Mapa de modos de falla:** pasa el mouse por dos o tres puntos para mostrar extractos.
5. **4. ¿Con cuánta anticipación?:** cambia el método a un baseline.

Exporta a 10–12 cuadros por segundo y 960 px de ancho, bajo 5 MB, como
`reports/figures/demo.gif`. El README ya apunta a esa ruta con un texto alternativo.
