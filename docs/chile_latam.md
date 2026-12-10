# Cómo aplicar FieldSignal en Chile y Latinoamérica

FieldSignal se construyó con datos de EE. UU. porque NHTSA publica cada queja con su texto y una
base completa de recalls. En Chile y la región la idea funciona igual (detectar a tiempo qué
combinación de marca, modelo, año y sistema acumula más fallas de lo normal), pero los datos
llegan por otros caminos. Esta nota propone cómo aterrizarlo. Es una propuesta: ninguna cifra de
resultado de este documento viene de un modelo ajustado con datos chilenos.

## 1. Qué cambia frente a EE. UU.

| Lo que usa el modelo | EE. UU. (este proyecto) | Chile | Región |
|---|---|---|---|
| Quejas con texto, por vehículo | NHTSA publica cada queja con marca, modelo, año, componente y narrativa | SERNAC recibe reclamos del mercado automotriz (más de 40.000 entre 2020 y junio de 2023, según su estudio) pero no encontramos una descarga abierta: se pueden pedir por Ley de Transparencia (Ley 20.285) | Brasil publica datos abiertos mensuales de consumidor.gov.br, clasificados por área, asunto y problema |
| Recalls (para saber si la alerta acertó) | Base de recalls de NHTSA | SERNAC publica cada llamado a revisión como alerta de seguridad (359 alertas de vehículos entre 2020 y junio de 2023) | Brasil: datos abiertos de campañas de chamamento (desde 2002); México: alertas de PROFECO en alertas.gob.mx; Colombia: campañas de seguridad supervisadas por la SIC |
| Exposición (cuántos vehículos circulan) | No está en NHTSA: es una limitación del proyecto | INE: 6,7 millones de permisos de circulación en 2024, por región y tipo; ANAC: ventas por marca y modelo | Registros nacionales de vehículos de cada país |
| Señales técnicas adicionales | — | Revisión técnica: el MTT analiza las causas de rechazo; el detalle por marca y modelo no está publicado y se puede pedir | Inspecciones vehiculares nacionales |

En corto: en Chile hay **menos quejas públicas con texto**, pero hay **recalls publicados** (la
etiqueta para evaluar) y **mejor información de exposición** que en la versión de EE. UU.

## 2. Quién lo usaría y con qué datos

El usuario más realista en Chile no es el regulador sino quien ya tiene los datos:

- **Importadores y distribuidores de marcas** (Chile es un mercado importador): garantías,
  órdenes de taller de la red de concesionarios, llamadas al servicio al cliente y reclamos
  SERNAC que reciben como empresa. Es la versión más rica: textos de técnicos, kilometraje y
  piezas cambiadas.
- **Aseguradoras y flotas** (arriendo, logística, minería): siniestros y mantenciones de miles de
  vehículos y máquinas iguales, con exposición conocida (horas o kilómetros).
- **SERNAC o el MTT**, para priorizar fiscalizaciones con reclamos y rechazos de revisión técnica.

## 3. Cómo se adapta el pipeline

1. **Ingesta**: reemplazar NHTSA por las fuentes del usuario (garantías, órdenes de taller,
   reclamos) con el mismo contrato: marca, modelo, año, sistema, fecha, texto, severidad.
2. **Privacidad (Ley 19.628 y la nueva Ley 21.719)**: agregar a `pii.py` reglas para RUT
   (12.345.678-9), patentes chilenas, teléfonos +56 y correos; en Brasil, CPF y placas. Mantener
   la regla de no publicar narrativas completas.
3. **Texto en español y portugués**: cambiar `all-MiniLM-L6-v2` por un modelo multilingüe (por
   ejemplo `paraphrase-multilingual-MiniLM-L12-v2`) y revisar las palabras de formulario propias
   de cada fuente.
4. **Pocos datos por celda**: con un mercado más chico, muchas combinaciones tienen pocas quejas.
   Agrupar por modelo y sistema sin año (o por plataforma), usar ventanas trimestrales y modelos
   jerárquicos que comparten información entre modelos de la misma marca.
5. **Tasas en vez de conteos**: dividir por vehículos en circulación o vendidos (ANAC, INE o
   registro propio). Es una mejora directa sobre la versión de EE. UU.
6. **Señal cruzada desde EE. UU.**: muchos modelos se venden en ambos mercados. Una alerta o un
   recall en NHTSA del mismo modelo global es un predictor natural para Chile. Requiere una
   tabla de equivalencias de nombres de modelos entre mercados.
7. **Etiquetas chilenas**: armar la tabla de llamados a revisión de SERNAC (fecha, marca,
   modelos, años, componente) y evaluar igual que aquí: backtest temporal, precisión con la
   capacidad del equipo y meses de anticipación frente a la fecha del llamado.

## 4. Hoja de ruta (estimación, no resultado)

| Fase | Qué se hace | Entregable |
|---|---|---|
| 0. Datos (2–4 semanas) | Solicitudes por Transparencia a SERNAC (reclamos automotrices por marca y modelo) y al MTT (rechazos de revisión técnica); tabla de alertas SERNAC; equivalencias de modelos con EE. UU. | Inventario y contrato de datos |
| 1. Piloto con un importador o flota | Garantías y órdenes de taller + señal cruzada de NHTSA + exposición | App con su top k mensual y backtest contra sus campañas |
| 2. Región | Brasil (consumidor.gov.br y recalls abiertos), México (PROFECO) y Colombia (SIC) | Modelo multipaís en español y portugués |

## 5. Riesgos

- **Datos personales**: los reclamos traen RUT, teléfonos y direcciones; se redactan al ingerir.
- **Reputación de marcas**: un ranking de reclamos no prueba un defecto; mantener el aviso y
  validar con ingenieros antes de cualquier comunicación externa.
- **Cobertura**: igual que en EE. UU., muchos recalls los inicia el fabricante sin reclamos
  previos; el sistema complementa la ingeniería de calidad, no la reemplaza.

## Fuentes consultadas

- SERNAC, alertas de seguridad de vehículos:
  <https://www.sernac.cl/portal/604/w3-article-78435.html>
- SERNAC, reclamos de la industria automotriz (estudio 2020 a junio de 2023):
  <https://sernac.cl/portal/619/w3-article-78452.html>
- INE, permisos de circulación 2024:
  <https://www.ine.gob.cl/sala-de-prensa/prensa/general/noticia/2025/08/14/permisos-de-circulaci%C3%B3n-crecieron-un-2-9-en-2024>
- ANAC, Anuario Automotriz 2026:
  <https://www.anac.cl/wp-content/uploads/2026/08/Anuario_Automotriz_ANAC_2026.pdf>
- ChileAtiende, revisión técnica:
  <https://www.chileatiende.gob.cl/fichas/23978>
- Brasil, datos abiertos de recall (Ministério da Justiça):
  <https://www.gov.br/mj/pt-br/acesso-a-informacao/dados-abertos/recall-campanhas-de-chamamento>
- Brasil, datos abiertos de consumidor.gov.br:
  <https://www.consumidor.gov.br/pages/dadosabertos/externo/>
- México, alertas de PROFECO (ejemplo):
  <https://www.gob.mx/cms/uploads/attachment/file/910218/ALERTA_RAPIDA_62_VOLKSWAGEN.pdf>
- Colombia, campañas de seguridad supervisadas por la SIC (nota de prensa):
  <https://noticias.autocosmos.com.co/2021/07/22/como-saber-si-un-vehiculo-comprado-en-colombia-esta-incluido-en-una-campana-de-seguridad-o-recall>

Consultadas en diciembre de 2026. Las cifras citadas son de esas fuentes, no de este proyecto.
