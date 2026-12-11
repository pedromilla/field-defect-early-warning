# FieldSignal — alerta temprana de defectos en campo con quejas de NHTSA

[![CI](https://github.com/pedromilla/field-defect-early-warning/actions/workflows/ci.yml/badge.svg)](https://github.com/pedromilla/field-defect-early-warning/actions/workflows/ci.yml)
![Python 3.11 | 3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-0E5A5C)
![Licencia: MIT](https://img.shields.io/badge/licencia-MIT-A4521B)

*[English version](README.md)*

> **Aviso.** Análisis histórico de demostración con datos públicos de NHTSA. Una queja es un
> reporte no verificado de un usuario: muchas quejas no prueban que exista un defecto, y este
> proyecto **no afirma defectos de ninguna marca ni modelo**. Los extractos de texto tienen como
> máximo 200 caracteres y se filtran datos personales.

![Demo animada: la app ordena las combinaciones marca-modelo-año-sistema del mes y muestra su exceso de quejas mes a mes, las quejas mensuales de una celda contra su banda esperada con alertas y recall, el mapa de modos de falla y la anticipación de los recalls detectados.](reports/figures/demo.gif)

## Resumen

<!-- results:tldr:start -->
- **Dolor:** un defecto se confirma meses después de las primeras quejas, y un equipo de calidad solo puede revisar unas pocas de las 73.854 combinaciones marca-modelo-año-sistema con quejas.
- **Modelo:** alertas por exceso de quejas (GLM + CUSUM) y LightGBM P(recall en 6 meses), probados contra los recalls reales de 2022-01 a 2026-05 sin mirar el futuro. Revisando 25 combinaciones al mes, 12,8 % tuvieron recall en 6 meses, contra 7,8 % del baseline de volumen (+5,0 pp, IC 95 % +1,6 pp a +8,2 pp) y 0,85 % al azar.
- **Decisión:** priorizar con la probabilidad del modelo (o P x severidad si pesa el daño posible) y usar las alertas CUSUM como contexto, no para ordenar: rinden menos que el volumen. 37 modos de falla del texto explican de qué se quejan los conductores.
<!-- results:tldr:end -->

## En palabras simples

<!-- results:plain:start -->
**El problema.** Un defecto en un vehículo suele confirmarse meses después de las
primeras quejas. NHTSA recibe cientos de miles de quejas y un equipo solo puede revisar unas
pocas combinaciones al mes.

**El método habitual** es mirar las que más quejas acumulan, o las que suben de golpe contra su
propio pasado.

**Lo que hace FieldSignal.** Calcula cuántas quejas serían normales para cada combinación
(según su historia, la edad del vehículo y el resto de sus quejas), marca las que se salen de
lo esperado y estima con un modelo la probabilidad de que llegue un recall en los 6 meses
siguientes.

**Resultado con datos reales (2022-01 a 2026-05).** Si el equipo revisa
25 combinaciones al mes, con la probabilidad del modelo **12,8 %** de ellas
tuvieron un recall en los 6 meses siguientes, contra 7,8 % del mejor método
habitual y 0,85 % al azar. Las alertas de exceso de quejas por sí
solas (5,0 %) no ordenan mejor que el método habitual. Y
23,4 % de las combinaciones con recall tenían quejas: el resto
(remolques, casas rodantes, equipos) no se puede anticipar con quejas.
<!-- results:plain:end -->

## Demo en vivo

- **App (Streamlit Community Cloud):** https://fieldsignal.streamlit.app/
- **Respaldo estático (reporte Quarto en GitHub Pages):**
  https://pedromilla.github.io/field-defect-early-warning/

Ambos leen resultados precalculados de `data/app/` y nunca entrenan. Pasos de despliegue:
[`docs/deploy.md`](docs/deploy.md).

### Cómo usar la demo (5 minutos, sin ser experto)

1. Lee la **«Guía rápida»** de arriba: el problema, por qué conviene y las palabras clave.
2. **1. Qué revisar este mes:** elige la capacidad de revisión; la tabla ordena las
   combinaciones por prioridad y dice qué pesó en cada una.
3. **2. Buscar un vehículo:** elige marca, modelo, año y sistema para ver sus quejas mensuales
   contra la banda esperada, sus alertas y su recall.
4. **3. Mapa de modos de falla** (por parecido del texto, no es geográfico): pasa el mouse
   por los puntos para leer extractos cortos y redactados, agrupados por modo de falla.
5. **4–5. Anticipación y resultados:** cuánto antes de cada recall apareció la señal y cómo se
   compara cada método con los habituales.

Cada sección empieza con su conclusión en una frase. Junto a cada gráfico, «Cómo leerlo» lo
resume en tres puntos y «Más detalle» lo explica completo.

## Datos y licencia

| Fuente | Licencia | Uso |
|---|---|---|
| Quejas de seguridad de NHTSA ODI (`static.nhtsa.gov/odi/ffdd/cmpl/`) | Obra del gobierno de EE. UU., dominio público | Conteos mensuales, severidad, narrativas |
| Recalls de NHTSA ODI (`static.nhtsa.gov/odi/ffdd/rcl/`) | Obra del gobierno de EE. UU., dominio público | Etiquetas del backtest |
| `sentence-transformers/all-MiniLM-L6-v2` | Apache 2.0 | Embeddings de las narrativas |

Alcance: vehículos, quejas y reportes de recall recibidos desde 2015, años modelo 2010 en
adelante (instantánea del 2026-12-10). Los campos personales (ciudad, VIN, concesionario, nombre
del conductor) nunca se leen y las narrativas se redactan antes de usarlas. Fuentes, checksums,
alcance y diccionario: [`data/README.md`](data/README.md). Datos: U.S. DOT, NHTSA, Office of
Defects Investigation.

## Enfoque

```mermaid
flowchart LR
  A[Quejas y recalls<br/>de NHTSA] --> B[Alcance, tipos,<br/>redacción de PII]
  B --> C[Modos de falla<br/>MiniLM + BERTopic]
  B --> D[Panel mensual por<br/>marca-modelo-año-sistema]
  D --> E[Quejas esperadas<br/>GLM Poisson, solo pasado]
  E --> F[Alertas CUSUM]
  D --> G[LightGBM P recall<br/>en 6 meses]
  F --> G
  G --> H[Prioridad = P x severidad<br/>top k por mes]
  H --> I[Backtest contra recalls<br/>y baselines]
```

1. **Ingesta y privacidad** (`ingest.py`, `pii.py`): lectura lazy con Polars, contratos y
   redacción por reglas de correos, teléfonos, VIN, números de caso, direcciones y nombres con
   tratamiento.
2. **Modos de falla** (`embed.py`, `topics.py`): BERTopic sobre una muestra de 40.000
   narrativas embebidas con MiniLM en CPU; un clasificador TF-IDF asigna todas las quejas.
3. **Alertas** (`alerts.py`): quejas esperadas por celda con un GLM de Poisson reajustado cada
   enero con rasgos solo del pasado, residuos de binomial negativa y una CUSUM de un lado; forma
   Weibull de las millas a la falla.
4. **Backtest y prioridad** (`backtest.py`): cada método ordena las celdas cada mes; una celda
   cuenta solo antes de su primer recall; LightGBM se reentrena cada enero con etiquetas ya
   conocidas; SHAP explica cada ranking.

## Resultados contra el baseline

<!-- results:tables:start -->
### Backtest contra recalls

Meses de prueba 2022-01 a 2026-05; cada combinación cuenta solo antes de su recall; etiqueta: recall en los 6 meses siguientes; 3.691 recalls evaluados (751 graves: incendio, no conducir o estacionar afuera).

| Método | Precisión@25 | Graves@25 | Recalls detectados | Anticipación mediana |
|---|--:|--:|--:|--:|
| LightGBM: P(recall en 6 meses) | 12,8 % | 3,8 % | 68 (1,8 %) | 5 meses |
| Baseline: quejas de los últimos 3 meses | 7,8 % | 0,0 % | 46 (1,2 %) | 6 meses |
| Baseline: z-score contra 12 meses | 7,7 % | 0,5 % | 108 (2,9 %) | 4 meses |
| CUSUM sobre residuos del GLM | 5,0 % | 0,0 % | 15 (0,4 %) | 9 meses |
| Prioridad = P x severidad | 9,4 % | 2,6 % | 57 (1,5 %) | 6 meses |

Precisión según la capacidad de revisión:

| Método | k = 10 | k = 25 | k = 50 |
|---|--:|--:|--:|
| LightGBM: P(recall en 6 meses) | 15,8 % | 12,8 % | 11,4 % |
| Baseline: quejas de los últimos 3 meses | 10,0 % | 7,8 % | 6,4 % |
| Baseline: z-score contra 12 meses | 8,1 % | 7,7 % | 6,8 % |
| CUSUM sobre residuos del GLM | 5,1 % | 5,0 % | 3,8 % |
| Prioridad = P x severidad | 6,8 % | 9,4 % | 8,6 % |

Diferencias pareadas por mes (IC 95 % bootstrap):

- LightGBM: P(recall en 6 meses) menos Baseline: quejas de los últimos 3 meses: +5,0 pp (+1,6 pp a +8,2 pp).
- CUSUM sobre residuos del GLM menos Baseline: quejas de los últimos 3 meses: −2,8 pp (−4,8 pp a −1,1 pp).
- Prioridad = P x severidad menos LightGBM: P(recall en 6 meses): −3,3 pp (−5,0 pp a −1,7 pp).
- Base al azar: 0,85 %.
<!-- results:tables:end -->

Reportes completos: [`reports/backtest.md`](reports/backtest.md),
[`reports/alerts.md`](reports/alerts.md), [`reports/topics.md`](reports/topics.md) y la
[model card](reports/model_card.es.md).

## Cómo reproducir

```bash
make setup     # Python 3.11/3.12; EXTRAS=pipeline,dev omite torch/BERTopic (CI)
make data      # descarga la instantánea de NHTSA (~210 MB) y arma las tablas
make features  # temas de modos de falla (la primera vez embebe 40.000 narrativas en CPU: horas)
make train     # panel mensual, GLM, CUSUM, Weibull
make evaluate  # backtest, LightGBM, tablas de la app, documentos generados
make app       # app Streamlit sobre data/app/
make test lint
```

`make all` corre data, features, train y evaluate. Semillas fijas (42). NHTSA actualiza los
archivos a diario, así que una instantánea posterior da conteos un poco distintos.

## Limitaciones, sesgos y ética

- **Las quejas no son defectos.** Son reportes no verificados y autoseleccionados; su volumen
  refleja el tamaño de la flota, la atención de los medios y el perfil de los dueños tanto como
  los defectos.
- **La mayoría de los recalls no se anticipa con quejas:** solo el 23 % de las combinaciones
  marca-modelo-año-sistema con recall tenía alguna queja; muchos recalls los inicia el
  fabricante sin una señal pública de quejas.
- **Precisión modesta:** incluso el mejor método encuentra un recall en una de cada ocho
  combinaciones revisadas; es una ayuda para priorizar, no un veredicto.
- **Marcas:** los rankings nombran marcas y modelos porque así se organizan las
  investigaciones; describen patrones de quejas, no defectos establecidos. Las etiquetas de los
  temas evitan nombres de marcas.
- **Privacidad:** las narrativas se redactan por reglas (sin modelo NER), así que el proyecto
  nunca republica narrativas completas.
- **La ponderación por severidad** es una decisión de negocio: no mejora la precisión.

## Cómo aplicarlo en Chile y Latinoamérica

La idea se traslada; los datos cambian. En Chile, SERNAC publica los llamados a revisión como
alertas de seguridad (la etiqueta para evaluar), pero no encontramos una descarga abierta de
reclamos: los primeros usuarios serían importadores, distribuidores y flotas con sus propias
garantías y órdenes de taller. Chile aporta lo que NHTSA no tiene, los vehículos en circulación
(INE, ANAC), para usar tasas en vez de conteos. Adaptaciones: reglas de privacidad para RUT y
patentes, un modelo de texto multilingüe, agrupar modelos con pocos reclamos y usar las alertas
de EE. UU. del mismo modelo global como señal temprana. Propuesta, fuentes y hoja de ruta:
[`docs/chile_latam.md`](docs/chile_latam.md).

## Próximos pasos

- Actualización mensual con GitHub Actions (nueva instantánea, alertas y rankings).
- Probabilidades calibradas y planificación de capacidad por semana.
- Redacción con NER y etiquetas de temas revisadas por un ingeniero (o un LLM pequeño medido
  con kappa).

Código bajo [licencia MIT](LICENSE) © Pedro Milla. Los datos conservan su licencia
original.
