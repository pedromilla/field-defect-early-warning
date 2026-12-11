"""Plain-language texts of the app (Spanish), for managers, general users and recruiters.

Every figure comes from metrics.json (precomputed reports); the texts hold none of their own.
"""

from __future__ import annotations

from fieldsignal.charts import METHOD_LABEL
from fieldsignal.fmt import MINUS, num, pct

DISCLAIMER = (
    "**Aviso.** Análisis histórico de demostración con datos públicos de NHTSA (Estados Unidos). "
    "Una queja es un reporte no verificado de un usuario: muchas quejas no prueban que exista un "
    "defecto, y esta app **no afirma defectos de ninguna marca ni modelo**. Los extractos de "
    "texto tienen como máximo 200 caracteres y se filtran datos personales."
)

INTRO = (
    "Ayuda a un equipo de calidad o de garantías a decidir **qué combinaciones de marca, modelo, "
    "año y sistema revisar primero cada mes**, con la capacidad que tiene, a partir de las "
    "quejas de los conductores. No hace falta saber estadística para usarla."
)


def why(m: dict) -> str:
    """The problem, the usual method and the honest result, with the backtest figures."""
    b = m["backtest"]
    ev = b["evaluation"]
    k = b["config"]["headline_k"]
    res = ev["methods"]
    best_base = max(("volume3", "zscore"), key=lambda x: res[x][f"k{k}"]["precision"])
    lgbm = res["probability"][f"k{k}"]
    base = res[best_base][f"k{k}"]
    cusum = res["cusum"][f"k{k}"]
    return f"""**El problema.** Un defecto en un vehículo suele confirmarse meses después de las
primeras quejas. NHTSA recibe cientos de miles de quejas y un equipo solo puede revisar unas
pocas combinaciones al mes.

**El método habitual** es mirar las que más quejas acumulan, o las que suben de golpe contra su
propio pasado.

**Lo que hace FieldSignal.** Calcula cuántas quejas serían normales para cada combinación
(según su historia, la edad del vehículo y el resto de sus quejas), marca las que se salen de
lo esperado y estima con un modelo la probabilidad de que llegue un recall en los 6 meses
siguientes.

**Resultado con datos reales ({b["test_first"]} a {b["test_last"]}).** Si el equipo revisa
{k} combinaciones al mes, con la probabilidad del modelo **{pct(lgbm["precision"])}** de ellas
tuvieron un recall en los 6 meses siguientes, contra {pct(base["precision"])} del mejor método
habitual y {pct(ev["prevalence"], decimals=2)} al azar. Las alertas de exceso de quejas por sí
solas ({pct(cusum["precision"])}) no ordenan mejor que el método habitual. Y
{pct(b["link"]["monitored_share"])} de las combinaciones con recall tenían quejas: el resto
(remolques, casas rodantes, equipos) no se puede anticipar con quejas."""


HOW_TO = """**Cómo usarla, en 4 pasos** (unos 5 minutos):

1. **Qué revisar este mes.** Elige cuántas combinaciones puede revisar tu equipo: la tabla las
   ordena por prioridad y explica qué pesó en cada una.
2. **Buscar un vehículo.** Elige marca, modelo, año y sistema para ver sus quejas mes a mes
   contra lo esperado, sus alertas y su recall, si lo hubo.
3. **Mapa de modos de falla.** Explora de qué se quejan los conductores: cada punto es una
   queja, agrupada con las que describen una falla parecida.
4. **Anticipación y resultados.** Mira cuánto antes del recall apareció la señal y cómo se
   compara cada método con el habitual.

Al final, la sección 6 propone cómo aplicarlo en Chile y Latinoamérica.

Cada sección abre con su conclusión; al lado del gráfico están los controles, **«Cómo
leerlo»** y, con un clic, **«Más detalle»**. En los gráficos: pasa el mouse para ver valores,
arrastra para acercar una zona y haz doble clic para volver."""

GLOSSARY = """- **Combinación o celda:** marca, modelo, año modelo y sistema del vehículo (por
  ejemplo, frenos o dirección), según la clasificación de NHTSA.
- **Queja:** reporte de un conductor a NHTSA; no está verificado.
- **Recall:** campaña de reparación que el fabricante reporta a NHTSA por un defecto de
  seguridad.
- **Quejas esperadas:** las que serían normales para esa combinación ese mes, según su pasado.
- **Alerta (CUSUM):** se enciende cuando las quejas superan lo esperado varios meses seguidos.
- **Probabilidad:** estimación del modelo de que la combinación tenga un recall en 6 meses.
- **Severidad:** proporción de sus quejas que mencionan choque, incendio, lesiones o muertes.
- **Precisión:** de las combinaciones revisadas, cuántas tuvieron recall después."""

TOPK = """**Qué muestra.** Las combinaciones que conviene revisar este mes (el último mes completo
de los datos), ordenadas por **prioridad: probabilidad de recall multiplicada por la severidad**.

- **Probabilidad:** de 0 a 100 %, qué tan probable es un recall en los próximos 6 meses según
  el modelo. Es baja en casi todas: los recalls son raros.
- **Severidad:** proporción de sus quejas con choque, incendio, lesiones o muertes.
- **Qué pesó:** las tres variables que más subieron la probabilidad de esa combinación.

**El mapa de calor** muestra, para las primeras filas, cuánto se salieron las quejas de lo
esperado cada mes: gris, lo esperado o menos; de crema a ciruela oscuro, cada vez más quejas de
lo normal. Las celdas vacías son meses sin datos.

**Cómo usarlo.** Mueve **«Capacidad de revisión»** a la cantidad que tu equipo puede revisar al
mes. Para ver el detalle de una combinación, búscala en la sección 2. La tabla se puede
descargar en CSV."""

SERIES = """**Qué muestra.** Las quejas de la combinación elegida, mes a mes.

- **Barras grises:** quejas recibidas cada mes.
- **Línea petróleo y banda sombreada:** las quejas esperadas y el rango normal (95 %). Una barra
  por encima de la banda es un mes anormalmente alto.
- **Triángulos cobre:** meses en alerta, cuando el exceso se acumula varios meses seguidos.
- **Línea punteada cobre:** el mes en que se reportó el recall, si lo hubo.

**Cómo leerlo.** Una buena señal temprana son triángulos **antes** de la línea del recall. Las
quejas suelen subir **después** del recall (los dueños reciben el aviso): esas no cuentan en la
evaluación.

**Cómo usarlo.** Elige marca, modelo, año y sistema en los selectores. Solo aparecen las 2.000
combinaciones con más quejas, más las priorizadas y las de recalls detectados."""

MAP = """**No es un mapa geográfico.** Es un mapa por parecido del texto: cada punto es una queja
de la muestra y las que describen fallas parecidas quedan cerca, sin importar dónde ocurrieron
(por privacidad, el proyecto no usa la ubicación de los conductores). Un modelo de lenguaje
convierte cada texto en números y UMAP los proyecta en dos dimensiones.

**Qué muestra.** Los colores son **modos de falla** encontrados automáticamente en el texto, con
su nombre escrito sobre el grupo: son las palabras más típicas (en inglés, como las quejas).

**Cómo leerlo.** Las posiciones no tienen unidades: solo importa la cercanía. Un grupo compacto
es un modo de falla bien definido (por ejemplo, la dirección asistida); la nube gris del centro
son quejas más generales. Al pasar el mouse
ves el modo de falla, el sistema, el año modelo y un extracto de la queja (máximo 200
caracteres, sin datos personales). Los puntos grises son otros temas o quejas sin un modo de
falla claro.

**Cómo usarlo.** Elige en el selector los modos de falla que quieres resaltar. Un clic en la
leyenda oculta un grupo; doble clic deja solo ese."""

LEADS = """**Qué muestra.** Los recalls que el método detectó: cada fila es una combinación con su
**primera señal** (círculo petróleo, cuando entró en las {k} primeras del mes) y el **recall**
(rombo cobre). La línea entre ambos es la anticipación.

**Cómo leerlo.** Más larga la línea, más tiempo tuvo el equipo para actuar. Solo cuentan
señales de los 12 meses anteriores al recall.

**Cómo usarlo.** Cambia el método en el selector para compararlos; pasa el mouse sobre los
puntos para ver fechas y la campaña de recall."""

RESULTS = """**Qué muestra.** De las combinaciones que cada método puso entre las primeras del mes,
qué proporción tuvo un recall en los 6 meses siguientes, para la capacidad de revisión elegida
(10, 25 o 50 al mes). Cobre es el modelo de este proyecto; gris, los métodos habituales y las
alertas solas. La línea punteada es lo que se obtendría eligiendo al azar.

**Cómo leerlo.** Más alto es mejor. La prueba es honesta: cada año el modelo se entrenó solo
con lo que se sabía en enero, y cada combinación se evalúa solo hasta su recall."""


def points(share: float) -> str:
    """A difference of two shares in percentage points, e.g. +5,0 puntos."""
    text = f"{share * 100:+.1f}".replace(".", ",").replace("-", MINUS)
    return f"{text} puntos"


def results_text(m: dict) -> str:
    """Paired comparisons and alarm statistics in plain words."""
    b = m["backtest"]
    k = b["config"]["headline_k"]
    lines = []
    for c in b["evaluation"]["comparisons"]:
        lines.append(
            f"- {METHOD_LABEL[c['a']]} frente a {METHOD_LABEL[c['b']]}: "
            f"{points(c['difference'])} de precisión@{k} (intervalo 95 %: "
            f"{points(c['ci_low'])} a {points(c['ci_high'])})."
        )
    t = b["threshold"]
    lines.append(
        f"- Como regla de sí o no, las alertas CUSUM marcan unas "
        f"{num(t['alarmed_cell_months_per_month'])} combinaciones por mes; "
        f"{pct(t['onsets_followed_by_recall_6m'])} de las alertas nuevas terminaron en recall "
        "dentro de 6 meses."
    )
    return "\n".join(lines)


CHILE = """**La idea funciona igual en Chile:** detectar a tiempo qué combinación de marca, modelo,
año y sistema acumula más fallas de lo normal. Lo que cambia son los datos.

| Lo que usa el modelo | En EE. UU. (esta demo) | En Chile | En la región |
|---|---|---|---|
| Quejas con texto | NHTSA publica cada queja | Reclamos a SERNAC (sin descarga abierta: se piden por Transparencia) y, sobre todo, datos propios: garantías, órdenes de taller, servicio al cliente | Brasil: datos abiertos de consumidor.gov.br |
| Recalls, para evaluar | Base de NHTSA | Llamados a revisión que SERNAC publica como alertas de seguridad | Brasil (datos abiertos), México (PROFECO), Colombia (SIC) |
| Vehículos en circulación | No disponible | INE (permisos de circulación) y ANAC (ventas por marca y modelo) | Registros nacionales |

**Qué se adapta:** reglas de privacidad para RUT, patentes y teléfonos +56; un modelo de texto
multilingüe; tasas por vehículo en circulación en vez de conteos; agrupar modelos y usar
trimestres cuando hay pocos reclamos; y aprovechar las alertas de EE. UU. del mismo modelo
global como señal temprana para Chile.

**Quién lo usaría primero:** un importador o una flota (arriendo, logística, minería), que ya
tiene garantías y mantenciones con textos de técnicos y sabe cuántos vehículos tiene.

Propuesta completa, con fuentes y hoja de ruta:
[docs/chile_latam.md](https://github.com/pedromilla/field-defect-early-warning/blob/main/docs/chile_latam.md)."""


# Three short reading tips per section, shown next to the chart (the full texts above stay one
# click away, under «Más detalle»).
TIPS = {
    "topk": [
        "Cada fila es una combinación de marca, modelo, año y sistema.",
        "Gris es lo esperado; más oscuro, más quejas de lo normal ese mes.",
        "La tabla explica qué pesó en la prioridad de cada una.",
    ],
    "series": [
        "Barras: quejas recibidas; línea y banda: lo esperado y su rango normal.",
        "Triángulos cobre: meses en alerta; línea punteada: el recall.",
        "Una buena señal temprana son triángulos antes del recall.",
    ],
    "map": [
        "Cada punto es una queja; las cercanas describen fallas parecidas.",
        "No es un mapa geográfico: los ejes no tienen unidades.",
        "Pasa el cursor para leer un extracto (máximo 200 caracteres).",
    ],
    "leads": [
        "Cada fila es un recall que el método detectó a tiempo.",
        "Círculo: primera señal; rombo: el recall.",
        "Más larga la línea, más tiempo para actuar.",
    ],
    "results": [
        "Más larga es mejor: de las revisadas, cuántas tuvieron recall.",
        "Cobre es el modelo de este proyecto; gris, los métodos habituales.",
        "La línea punteada es lo que se obtendría al azar.",
    ],
}
