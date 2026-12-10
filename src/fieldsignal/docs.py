"""Generated blocks of the READMEs, the model cards and the portfolio case page.

Every figure comes from the reports written by the pipeline (reports/*.json); blocks sit between
`<!-- results:NAME:start -->` and `<!-- results:NAME:end -->` markers and are replaced in place.

    python -m fieldsignal.docs [--site PATH]
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path

from fieldsignal import guide
from fieldsignal.config import REPORTS, ROOT
from fieldsignal.fmt import MINUS, num, pct

EN_DASH = chr(0x2013)

log = logging.getLogger(__name__)

METHODS = ("probability", "volume3", "zscore", "cusum", "priority")
LABEL = {
    "en": {
        "probability": "LightGBM P(recall within 6 months)",
        "volume3": "Baseline: complaints in the last 3 months",
        "zscore": "Baseline: z-score vs the previous 12 months",
        "cusum": "CUSUM on GLM residuals",
        "priority": "Priority = P x severity",
    },
    "es": {
        "probability": "LightGBM: P(recall en 6 meses)",
        "volume3": "Baseline: quejas de los últimos 3 meses",
        "zscore": "Baseline: z-score contra 12 meses",
        "cusum": "CUSUM sobre residuos del GLM",
        "priority": "Prioridad = P x severidad",
    },
}


def load(reports_dir: Path = REPORTS) -> dict:
    """The JSON reports of steps 4.3 to 4.5."""
    read = lambda name: json.loads((reports_dir / name).read_text(encoding="utf-8"))  # noqa: E731
    return {
        "backtest": read("backtest.json"),
        "alerts": read("alerts.json"),
        "topics": read("topics.json"),
    }


def points(share: float, lang: str) -> str:
    """Difference of two shares in percentage points."""
    if lang == "es":
        return f"{share * 100:+.1f}".replace(".", ",").replace("-", MINUS) + " pp"
    return f"{share * 100:+.1f}".replace("-", MINUS) + " pp"


def tldr(r: dict, lang: str) -> str:
    b, a, t = r["backtest"], r["alerts"], r["topics"]
    ev, k = b["evaluation"], b["config"]["headline_k"]
    lg, vol = ev["methods"]["probability"][f"k{k}"], ev["methods"]["volume3"][f"k{k}"]
    cmp = next(c for c in ev["comparisons"] if c["a"] == "probability")
    if lang == "es":
        return "\n".join(
            [
                f"- **Dolor:** un defecto se confirma meses después de las primeras quejas, y "
                f"un equipo de calidad solo puede revisar unas pocas de las "
                f"{num(a['cells'], lang)} combinaciones marca-modelo-año-sistema con quejas.",
                f"- **Modelo:** alertas por exceso de quejas (GLM + CUSUM) y LightGBM "
                f"P(recall en 6 meses), probados contra los recalls reales de {b['test_first']} "
                f"a {b['test_last']} sin mirar el futuro. Revisando {k} combinaciones al mes, "
                f"{pct(lg['precision'], lang)} tuvieron recall en 6 meses, contra "
                f"{pct(vol['precision'], lang)} del baseline de volumen "
                f"({points(cmp['difference'], lang)}, IC 95 % {points(cmp['ci_low'], lang)} a "
                f"{points(cmp['ci_high'], lang)}) y {pct(ev['prevalence'], lang, decimals=2)} "
                f"al azar.",
                f"- **Decisión:** priorizar con la probabilidad del modelo (o P x severidad si "
                f"pesa el daño posible) y usar las alertas CUSUM como contexto, no para ordenar: "
                f"rinden menos que el volumen. {t['failure_modes']} modos de falla del texto "
                f"explican de qué se quejan los conductores.",
            ]
        )
    return "\n".join(
        [
            f"- **Pain:** a defect is confirmed months after the first complaints, and a quality "
            f"team can review only a few of the {num(a['cells'], lang)} make-model-year-system "
            f"combinations with complaints.",
            f"- **Model:** excess-complaint alerts (GLM + CUSUM) and a LightGBM P(recall within "
            f"6 months), tested against real recalls from {b['test_first']} to {b['test_last']} "
            f"without look-ahead. Reviewing {k} combinations a month, "
            f"{pct(lg['precision'], lang)} had a recall within 6 months, vs "
            f"{pct(vol['precision'], lang)} for the volume baseline "
            f"({points(cmp['difference'], lang)}, 95% CI {points(cmp['ci_low'], lang)} to "
            f"{points(cmp['ci_high'], lang)}) and {pct(ev['prevalence'], lang, decimals=2)} at "
            f"random.",
            f"- **Decision:** rank with the model's probability (or P x severity when potential "
            f"harm matters more) and use CUSUM alerts as context, not for ranking: they do worse "
            f"than volume. {t['failure_modes']} failure modes found in the text explain what "
            f"drivers complain about.",
        ]
    )


def plain(r: dict, lang: str) -> str:
    """'In plain words': the app's explanation (es) or its English version."""
    if lang == "es":
        return guide.why({"backtest": r["backtest"]})
    b = r["backtest"]
    ev, k = b["evaluation"], b["config"]["headline_k"]
    res = ev["methods"]
    best = max(("volume3", "zscore"), key=lambda x: res[x][f"k{k}"]["precision"])
    return (
        "**The problem.** A defect in a vehicle is usually confirmed months after the first "
        "complaints. NHTSA receives hundreds of thousands of complaints, and a team can only "
        "look into a few combinations a month.\n\n"
        "**The usual method** is to look at the ones with the most complaints, or the ones "
        "that jump against their own past.\n\n"
        "**What FieldSignal does.** It estimates how many complaints would be normal for each "
        "combination (from its history, the vehicle's age and its other complaints), flags "
        "those that go beyond, and estimates the probability of a recall in the next 6 "
        "months.\n\n"
        f"**Result on real data ({b['test_first']} to {b['test_last']}).** If the team reviews "
        f"{k} combinations a month, with the model's probability "
        f"**{pct(res['probability'][f'k{k}']['precision'], 'en')}** of them had a recall in the "
        f"next 6 months, vs {pct(res[best][f'k{k}']['precision'], 'en')} for the best usual "
        f"method and {pct(ev['prevalence'], 'en', decimals=2)} at random. Excess-complaint "
        f"alerts alone ({pct(res['cusum'][f'k{k}']['precision'], 'en')}) do not rank better "
        f"than the usual method. And {pct(b['link']['monitored_share'], 'en')} of the recalled "
        "combinations had complaints: the rest (trailers, motorhomes, equipment) cannot be "
        "anticipated from complaints."
    )


def results(r: dict, lang: str, level: str = "###") -> str:
    """Results tables: headline k, precision by capacity, paired comparisons."""
    b = r["backtest"]
    ev, k, ks = b["evaluation"], b["config"]["headline_k"], b["config"]["ks"]
    es = lang == "es"
    lines = [
        f"{level} {'Backtest contra recalls' if es else 'Backtest against recalls'}",
        "",
        (
            f"Meses de prueba {b['test_first']} a {b['test_last']}; cada combinación cuenta solo "
            f"antes de su recall; etiqueta: recall en los 6 meses siguientes; "
            f"{num(ev['recalls_evaluated'], lang)} recalls evaluados "
            f"({num(ev['severe_recalls_evaluated'], lang)} graves: incendio, no conducir o "
            f"estacionar afuera)."
            if es
            else f"Test months {b['test_first']} to {b['test_last']}; a combination counts only "
            f"before its recall; label: recall in the next 6 months; "
            f"{num(ev['recalls_evaluated'], lang)} recalls evaluated "
            f"({num(ev['severe_recalls_evaluated'], lang)} severe: fire, do not drive or park "
            f"outside)."
        ),
        "",
        (
            f"| Método | Precisión@{k} | Graves@{k} | Recalls detectados | Anticipación mediana |"
            if es
            else f"| Method | Precision@{k} | Severe@{k} | Recalls detected | Median lead |"
        ),
        "|---|--:|--:|--:|--:|",
    ]
    for method in METHODS:
        x = ev["methods"][method][f"k{k}"]
        lead = x["median_lead_months"]
        months = "meses" if es else "months"
        lines.append(
            f"| {LABEL[lang][method]} | {pct(x['precision'], lang)} | "
            f"{pct(x['precision_severe'], lang)} | {num(x['detected'], lang)} "
            f"({pct(x['detected_share'], lang)}) | "
            f"{'—' if lead is None else f'{num(lead, lang)} {months}'} |"
        )
    lines += [
        "",
        ("Precisión según la capacidad de revisión:" if es else "Precision by review capacity:"),
        "",
        f"| {'Método' if es else 'Method'} | " + " | ".join(f"k = {x}" for x in ks) + " |",
        "|---|" + "--:|" * len(ks),
    ]
    for method in METHODS:
        cells = " | ".join(pct(ev["methods"][method][f"k{x}"]["precision"], lang) for x in ks)
        lines.append(f"| {LABEL[lang][method]} | {cells} |")
    lines += [
        "",
        (
            "Diferencias pareadas por mes (IC 95 % bootstrap):"
            if es
            else "Paired differences by month (95% bootstrap CI):"
        ),
        "",
    ]
    for c in ev["comparisons"]:
        lines.append(
            f"- {LABEL[lang][c['a']]} {'menos' if es else 'minus'} {LABEL[lang][c['b']]}: "
            f"{points(c['difference'], lang)} ({points(c['ci_low'], lang)} "
            f"{'a' if es else 'to'} {points(c['ci_high'], lang)})."
        )
    base = "Base al azar" if es else "Random base rate"
    lines.append(f"- {base}: {pct(ev['prevalence'], lang, decimals=2)}.")
    return "\n".join(lines)


def key_result(r: dict, lang: str) -> str:
    """One line for the portfolio cards (profile.yaml RESULTADO_CLAVE_P01)."""
    b = r["backtest"]
    ev, k = b["evaluation"], b["config"]["headline_k"]
    lg, vol = ev["methods"]["probability"][f"k{k}"], ev["methods"]["volume3"][f"k{k}"]
    if lang == "es":
        return (
            f"Revisando {k} combinaciones al mes, {pct(lg['precision'], lang)} tuvieron recall "
            f"en 6 meses frente a {pct(vol['precision'], lang)} del baseline de volumen "
            f"(recalls {b['test_first'][:4]}{EN_DASH}{b['test_last'][:4]})"
        )
    return (
        f"Reviewing {k} combinations a month, {pct(lg['precision'], lang)} had a recall within "
        f"6 months vs {pct(vol['precision'], lang)} for the volume baseline "
        f"(recalls {b['test_first'][:4]}{EN_DASH}{b['test_last'][:4]})"
    )


def inject(text: str, name: str, content: str) -> str:
    """Replace the block between the start and end markers of `name` (markers kept)."""
    start, end = f"<!-- results:{name}:start -->", f"<!-- results:{name}:end -->"
    pattern = re.compile(re.escape(start) + r".*?" + re.escape(end), re.S)
    if len(pattern.findall(text)) != 1:
        raise ValueError(f"expected one '{name}' results block")
    return pattern.sub(lambda _: f"{start}\n{content}\n{end}", text)


def refresh(path: Path, r: dict, lang: str, level: str = "###") -> bool:
    """Fill the blocks a document has; False when it has none."""
    text = path.read_text(encoding="utf-8")
    if "<!-- results:" not in text:
        return False
    for name, make in (("tldr", tldr), ("plain", plain)):
        if f"results:{name}:" in text:
            text = inject(text, name, make(r, lang))
    if "results:key:" in text:
        text = inject(text, "key", key_result(r, lang))
    if "results:tables:" in text:
        text = inject(text, "tables", results(r, lang, level))
    path.write_text(text, encoding="utf-8", newline="\n")
    return True


def run(root: Path = ROOT, reports_dir: Path = REPORTS) -> None:
    """Refresh the READMEs and the model cards, and write reports/key_result.json."""
    r = load(reports_dir)
    (reports_dir / "key_result.json").write_text(
        json.dumps(
            {lang: key_result(r, lang) for lang in ("en", "es")}, ensure_ascii=False, indent=2
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    for path, lang in (
        (root / "README.md", "en"),
        (root / "README.es.md", "es"),
        (reports_dir / "model_card.md", "en"),
        (reports_dir / "model_card.es.md", "es"),
    ):
        if path.exists() and refresh(path, r, lang):
            log.info("refreshed %s", path.name)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--site", type=Path, help="portfolio case page to fill (Spanish)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.site:
        refresh(args.site, load(), "es")
        log.info("filled %s", args.site)
    else:
        run()


if __name__ == "__main__":
    main()
