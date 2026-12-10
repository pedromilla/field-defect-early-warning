# Model card — FieldSignal

*[English version](model_card.md)*

Alerta temprana de defectos en campo a partir de quejas de NHTSA. Tres componentes: modos de
falla a partir de las narrativas (MiniLM + BERTopic), alertas por exceso de quejas por marca,
modelo, año modelo y sistema (GLM de Poisson + CUSUM), y una probabilidad de recall en 6 meses
(LightGBM) que ordena las combinaciones que un equipo de calidad debería revisar primero, con la
opción de ponderarla por severidad.

## Uso previsto

- **Usuario:** ingeniero de calidad en campo o de garantías, o analista de seguridad.
- **Decisión que apoya:** qué combinaciones marca-modelo-año-sistema revisar primero cada mes,
  según la capacidad del equipo (por ejemplo 25 al mes).
- **Fuera de alcance:** declarar que existe un defecto, juzgar a fabricantes, decisiones legales
  o regulatorias, y cualquier uso sobre personas. Los rankings ayudan a priorizar y los revisan
  ingenieros.

## Datos

- **Fuentes:** quejas y recalls de NHTSA ODI, dominio público; ver
  [`data/README.md`](../data/README.md) para checksums, alcance y diccionario.
- **Alcance:** vehículos, recibidos desde 2015, años modelo 2010 en adelante; instantánea del
  2026-12-10.
- **Privacidad:** los campos personales nunca se leen; las narrativas se redactan con reglas
  antes de usarlas; la app muestra extractos de 200 caracteres como máximo.
- **Modelo:** `sentence-transformers/all-MiniLM-L6-v2` (Apache 2.0) en una versión fijada.

## Evaluación

- **Esquema de validación:** temporal. El GLM se reajusta cada enero con los 36 meses previos y
  rasgos solo del pasado; LightGBM se reajusta cada enero con meses cuya etiqueta de 6 meses ya
  se conocía; cada combinación se evalúa solo antes de su primer recall, así que las quejas
  causadas por un recall nunca cuentan. Meses de prueba 2022-01 a 2026-05, iguales para todos
  los métodos.
- **Baselines:** quejas de los últimos 3 meses y un z-score contra los 12 meses previos.
- **Temas:** un asignador TF-IDF reproduce las etiquetas de BERTopic en narrativas reservadas;
  ver [`topics.md`](topics.md).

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

Generado por `make evaluate` ([`src/fieldsignal/docs.py`](../src/fieldsignal/docs.py)). Las
alertas CUSUM ordenan peor que el baseline de volumen: cuando el exceso de una combinación se
acumula, la alerta dura meses y el ranking se llena de señales viejas. Lo que más pesa en
LightGBM según SHAP es la edad del vehículo y el sistema, y después el volumen de quejas y los
recalls previos del mismo vehículo y de la marca: los recalls dependen de factores estructurales
tanto como de alzas de quejas.

## Limitaciones

- Solo el 23 % de las combinaciones con recall tenía quejas; los recalls de remolques, casas
  rodantes y equipos, y los que inicia el fabricante sin quejas públicas, no se pueden anticipar.
- La precisión es modesta en términos absolutos (un recall cada ocho combinaciones revisadas),
  aunque es unas 15 veces la base al azar.
- El volumen de quejas depende del tamaño de la flota, la atención de los medios y los dueños;
  los datos no traen exposición (vehículos en circulación).
- Las millas vienen solo de fallas (sin censura), así que la forma Weibull es un diagnóstico.
- Una sola instantánea de datos que NHTSA sigue revisando.

## Sesgos y equidad

- No se evalúa a personas. Los vehículos populares y las marcas cuyos dueños se quejan más en
  línea reciben más atención; los rankings nombran marcas y modelos porque así se organizan las
  investigaciones, no porque haya un defecto establecido.
- Las etiquetas de los temas excluyen nombres de marcas, modelos, fabricantes y proveedores.

## Consideraciones éticas

- Un aviso visible dice que las quejas no están verificadas y que no se afirma ningún defecto.
- Los extractos tienen como máximo 200 caracteres después de redactar; nunca se republican
  narrativas completas.
- La ponderación por severidad (choque, incendio, lesiones, muertes) antepone el daño posible;
  es una decisión del equipo, no un mejor predictor.

## Reproducibilidad

`make setup && make all` con Python 3.11 o 3.12, dependencias fijadas y semillas fijas; el
primer `make features` embebe 40.000 narrativas en CPU (horas), las siguientes corridas usan el
caché.
