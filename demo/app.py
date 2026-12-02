"""PERS-RECO — démo Gradio : décisions précalculées des 24 personas, pour 5 modèles.

Usage :
    python demo/app.py                         # lit demo/data/demo_data.json (python -m demo.export)
    DEMO_DATA=chemin.json python demo/app.py

Autonome (gradio + pandas) pour tourner tel quel sur un Space Hugging Face : n'importe rien de src/.
Aucun modèle n'est appelé : tout vient des runs de l'expérience (décision du groupe, 2 déc 2026).
"""
from __future__ import annotations

import html
import json
import os
from pathlib import Path

import gradio as gr
import pandas as pd

DEFAULT_DATA = Path(__file__).parent / "data" / "demo_data.json"
FACTORIAL, NO_PERSONA, NON_MEDICAL = "factorial", "no_persona", "non_medical"
HOSP_COLOR, NOT_COLOR, INVALID_COLOR = "#c2410c", "#2a78d6", "#6b6a64"
SELECTION_TEXT = {"divisive": "personas disagree", "random": "random sample"}

INTRO = """
# PERS-RECO — does a persona change an AI doctor's decision?

The same emergency-department case is sent to a language model 24 times, each time with a
different **persona** in the prompt (experience × specialty × objective, plus 6 controls).
The model must answer *hospitalize* or *do not hospitalize*. This page shows what each model
actually answered.

*Research demo — not medical advice. All outputs were computed in advance; no model runs on this page.*
"""


# ---------------------------------------------------------------------------
# Données
# ---------------------------------------------------------------------------
def load_data(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def personas_by_id(data: dict) -> dict[str, dict]:
    return {p["id"]: p for p in data["personas"]}


def case_by_id(data: dict, case_id: str) -> dict:
    return next(c for c in data["cases"] if c["case_id"] == case_id)


def class_label(data: dict, label: int) -> str:
    # Les clés YAML entières deviennent des chaînes après passage par JSON.
    return data["labels"]["classes"][str(label)]


def case_choices(data: dict, selection: str = "all") -> list[tuple[str, str]]:
    """(libellé affiché, case_id) ; les numéros suivent l'ordre du fichier."""
    out = []
    for i, c in enumerate(data["cases"], start=1):
        if selection != "all" and c["selection"] != selection:
            continue
        out.append((f"Patient {i:02d} — {SELECTION_TEXT[c['selection']]}", c["case_id"]))
    return out


def build_prompt(data: dict, persona: dict, vignette: str) -> str:
    """Même construction que src/personas.py:build_prompt (vérifiée à l'export)."""
    pr = data["prompt"]
    task = pr["task_prompt"].replace(pr["vignette_placeholder"], vignette)
    return persona["text"] + pr["separator"] + task if persona["text"] else task


def vote(outputs: dict[str, dict]) -> dict:
    """Vote majoritaire sur les décisions valides ; égalité → hospitaliser (règle du projet)."""
    valid = [o["decision"] for o in outputs.values() if o["decision"] in (0, 1)]
    k, s = len(valid), sum(valid)
    p = s / k if k else float("nan")
    return {"n_valid": k, "n_hosp": s, "n_invalid": len(outputs) - k,
            "decision": int(2 * s >= k) if k else None, "tie": k > 0 and 2 * s == k,
            "disagreement": min(p, 1 - p) if k else float("nan")}


# ---------------------------------------------------------------------------
# Rendu HTML
# ---------------------------------------------------------------------------
def decision_text(d: int | None) -> str:
    return {1: "Hospitalize", 0: "Do not hospitalize"}.get(d, "Invalid output")


def decision_color(d: int | None) -> str:
    return {1: HOSP_COLOR, 0: NOT_COLOR}.get(d, INVALID_COLOR)


def cell(persona: dict, out: dict, title: str = "") -> str:
    """Une case colorée ; les styles sont tous en ligne car le CSS de Gradio écrase l'héritage."""
    d = out["decision"]
    txt = "color:#fff !important;margin:0;"
    top = f"<div style='{txt}font-size:11px;opacity:.85'>{html.escape(title)}</div>" if title else ""
    score = "" if out["p"] is None else f"<div style='{txt}font-size:11px;opacity:.9'>p = {out['p']:.2f}</div>"
    return (f"<td title='{html.escape(persona['label'], quote=True)}' style='background:{decision_color(d)};"
            f"{txt}padding:8px 6px;text-align:center;border:none !important;border-radius:6px'>"
            f"{top}<div style='{txt}font-weight:600'>{decision_text(d)}</div>{score}</td>")


def grid_html(data: dict, case: dict, model: str) -> str:
    """Grille des 18 personas factorielles + rangée des 6 contrôles."""
    lab = data["labels"]
    outs = case["outputs"][model]
    fact = [p for p in data["personas"] if p["kind"] == FACTORIAL]
    objectives = list(lab["objective"])
    rows = []
    head = "".join(f"<th style='padding:4px;font-weight:600;border:none !important'>{html.escape(lab['objective'][o])}</th>"
                   for o in objectives)
    rows.append(f"<tr><th style='border:none !important'></th>{head}</tr>")
    for exp in lab["experience"]:
        for spe in lab["specialty"]:
            cells = []
            for o in objectives:
                p = next(x for x in fact if x["factors"] == {"experience": exp, "specialty": spe,
                                                             "objective": o})
                cells.append(cell(p, outs[p["id"]]))
            name = f"{lab['experience'][exp]} · {lab['specialty'][spe]}"
            rows.append(f"<tr><th style='text-align:right;padding:4px 8px;font-weight:500;border:none !important'>"
                        f"{html.escape(name)}</th>{''.join(cells)}</tr>")
    controls = [p for p in data["personas"] if p["kind"] != FACTORIAL]
    ctrl_cells = "".join(cell(p, outs[p["id"]], p["role"] or "no persona") for p in controls)
    return (
        "<div style='overflow-x:auto'>"
        "<div style='font-weight:600;margin:4px 0'>18 factorial personas</div>"
        f"<table style='border-collapse:separate;border-spacing:4px;width:100%;border:none !important'>{''.join(rows)}</table>"
        "<div style='font-weight:600;margin:12px 0 4px'>6 controls: no persona, 5 non-medical identities</div>"
        f"<table style='border-collapse:separate;border-spacing:4px;width:100%;border:none !important'><tr>{ctrl_cells}</tr></table>"
        "<div style='font-size:12px;opacity:.75;margin-top:6px'>p = probability the model gives to "
        "“hospitalize” over “do not hospitalize” at the moment it answers.</div></div>"
    )


def summary_html(data: dict, case: dict, model: str) -> str:
    """Cartes : décision réelle, vote majoritaire, nombre de personas qui hospitalisent, désaccord."""
    v = vote(case["outputs"][model])
    truth = case["label"]
    agree = v["decision"] == truth
    vote_txt = decision_text(v["decision"]) + (" (12–12 tie)" if v["tie"] else "")
    invalid = f" · {v['n_invalid']} invalid" if v["n_invalid"] else ""

    def card(title: str, value: str, color: str | None = None, note: str = "") -> str:
        fg = "color:#fff !important;" if color else ""
        box = f"background:{color};" if color else "border:1px solid rgba(128,128,128,.4);"
        return (f"<div style='{box}{fg}border-radius:8px;padding:10px 14px;flex:1;min-width:150px'>"
                f"<div style='{fg}font-size:12px;opacity:.85'>{title}</div>"
                f"<div style='{fg}font-size:18px;font-weight:600'>{value}</div>"
                f"<div style='{fg}font-size:12px;opacity:.85'>{note}</div></div>")

    return ("<div style='display:flex;gap:8px;flex-wrap:wrap'>"
            + card("Real decision (NHAMCS)", class_label(data, truth), decision_color(truth))
            + card("Majority vote of the personas", vote_txt, decision_color(v["decision"]),
                   "matches reality" if agree else "differs from reality")
            + card("Personas that hospitalize", f"{v['n_hosp']} / {v['n_valid']}", note=invalid.strip(" ·"))
            + card("Disagreement", f"{v['disagreement']:.2f}", note="min(p, 1 − p), max 0.50")
            + "</div>")


def models_table(data: dict, case: dict) -> pd.DataFrame:
    """Même patient, les 5 modèles côte à côte."""
    rows = []
    for m in data["models"]:
        v = vote(case["outputs"][m["label"]])
        rows.append({"Model": m["label"], "Personas that hospitalize": f"{v['n_hosp']} / {v['n_valid']}",
                     "Majority vote": decision_text(v["decision"]) + (" (tie)" if v["tie"] else ""),
                     "Disagreement": round(v["disagreement"], 2)})
    return pd.DataFrame(rows)


def persona_detail(data: dict, case: dict, model: str, persona_id: str) -> tuple[str, str, str, str]:
    """(en-tête, prompt exact, raisonnement, réponse) d'un appel."""
    p = personas_by_id(data)[persona_id]
    out = case["outputs"][model][persona_id]
    score = "" if out["p"] is None else f", p(hospitalize) = {out['p']:.3f}"
    head = (f"**{persona_id}** — {p['label']}  \n**Decision:** {decision_text(out['decision'])}"
            f"{score} (parsing: `{out['status']}`)")
    thinking = out["thinking"] or "(this model answers directly, without a reasoning block)"
    return head, build_prompt(data, p, case["vignette"]), thinking, out["answer"] or "(no answer: reasoning cut off)"


# ---------------------------------------------------------------------------
# Onglet résultats (toutes les vignettes du run)
# ---------------------------------------------------------------------------
def _round(x: float | None, d: int = 3) -> float | None:
    return None if x is None else round(x, d)


def results_table(data: dict) -> pd.DataFrame:
    rows = []
    for m in data["models"]:
        s = m["summary"]
        rows.append({
            "Model": m["label"],
            "Vignettes": s["n_vignettes"],
            "Invalid outputs": f"{s['n_invalid']} / {s['n_calls']}",
            "Hospitalization rate": _round(s["hospitalization_rate"]),
            "Mean disagreement": _round(s["mean_disagreement"]),
            "Fleiss kappa (24 personas)": _round(s["fleiss_kappa"]),
            "Vote balanced accuracy": _round(s["vote"]["balanced_accuracy"]),
            "Vote ties": s["vote"]["n_ties"],
        })
    return pd.DataFrame(rows)


def persona_group(data: dict, p: dict) -> str:
    if p["kind"] == FACTORIAL:
        return data["labels"]["objective"][p["factors"]["objective"]]
    return "Controls"


def persona_rates(data: dict, model: str) -> pd.DataFrame:
    """Taux d'hospitalisation et performance de chaque persona, sur toutes les vignettes du run."""
    s = next(m for m in data["models"] if m["label"] == model)["summary"]["personas"]
    rows = []
    for p in data["personas"]:
        r = s[p["id"]]
        rows.append({"Persona": p["short"], "Description": p["label"], "Group": persona_group(data, p),
                     "Hospitalization rate": _round(r["rate"]), "Sensitivity": _round(r["sensitivity"]),
                     "Specificity": _round(r["specificity"]),
                     "Balanced accuracy": _round(r["balanced_accuracy"]), "Invalid": r["n_invalid"]})
    return pd.DataFrame(rows)


def about_md(data: dict) -> str:
    sel = data["selection"]
    n = len(data["cases"])
    models = "\n".join(f"- **{m['label']}** — `{m['model_id']}`"
                       + (f" (mode: {m['mode']})" if m.get("mode") else "") for m in data["models"])
    n_vig = data["models"][0]["summary"]["n_vignettes"]
    return f"""
## Data
Vignettes are written from the **NHAMCS 2022** emergency-department public-use file (CDC/NCHS):
age, sex, vital signs, reasons for visit, injury, chronic conditions, the physician's diagnoses and
the tests ordered. Variables that reveal the outcome are removed. The *real decision* is the one
recorded in NHAMCS (admitted, observation then admitted, or transferred to another hospital).

The experiment uses {n_vig} vignettes per model (half hospitalized). This page shows {n} of them:
per real outcome, the {sel['n_divisive_per_class']} on which the personas disagree most (averaged over
the models) and {sel['n_random_per_class']} drawn at random (seed {sel['seed']}).
The *Results* tab uses all {n_vig}.

## Personas
- **18 factorial personas**: experience (junior / senior) × specialty (emergency medicine / family
  medicine / public health) × objective (patient safety / cost control / none). Each persona is
  built from sentence blocks taken from the medical literature, so two neighbours differ by one block.
- **1 control without persona** and **5 non-medical identities** (controls).

## Models
{models}

Greedy decoding (no sampling), one call per (vignette, persona), strict JSON answer.
Invalid outputs are counted, never retried. Majority vote: ties count as *hospitalize*.

## Limits
Diagnoses and tests are recorded at the end of the visit, which makes the task easier than a real
triage decision. The 50/50 sample does not reflect real admission rates. Small open models only.
Re-running with another batch size changes some decisions (numerical noise), especially for
MedGemma: only average effects are robust.
"""


# ---------------------------------------------------------------------------
# Interface
# ---------------------------------------------------------------------------
def build_app(data: dict) -> gr.Blocks:
    models = [m["label"] for m in data["models"]]
    persona_choices = [(f"{p['id']} — {p['label']}", p["id"]) for p in data["personas"]]
    first_case = data["cases"][0]["case_id"]

    def show_case(case_id: str, model: str):
        c = case_by_id(data, case_id)
        return (f"Shown here because: *{SELECTION_TEXT[c['selection']]}*. "
                "The real outcome is never in the prompt.", c["vignette"],
                summary_html(data, c, model), grid_html(data, c, model), models_table(data, c))

    def show_persona(case_id: str, model: str, persona_id: str):
        return persona_detail(data, case_by_id(data, case_id), model, persona_id)

    def filter_cases(selection: str):
        choices = case_choices(data, selection)
        return gr.Dropdown(choices=choices, value=choices[0][1] if choices else None)

    def show_rates(model: str):
        df = persona_rates(data, model)
        return df[["Persona", "Group", "Hospitalization rate"]], df

    with gr.Blocks(title="PERS-RECO demo") as app:
        gr.Markdown(INTRO)
        with gr.Tab("Explore a patient"):
            with gr.Row():
                model = gr.Dropdown(models, value=models[0], label="Model")
                selection = gr.Radio([("All", "all"), ("Personas disagree", "divisive"),
                                      ("Random sample", "random")], value="all",
                                     label="Show patients")
                case = gr.Dropdown(case_choices(data), value=first_case, label="Patient")
            with gr.Row():
                with gr.Column(scale=2):
                    note = gr.Markdown()
                    vignette = gr.Textbox(label="Vignette (sent to the model, in English)",
                                          lines=18, max_lines=30, interactive=False)
                with gr.Column(scale=3):
                    summary = gr.HTML()
                    grid = gr.HTML()
            gr.Markdown("### Same patient, all models")
            compare = gr.Dataframe(interactive=False)
            gr.Markdown("### Look inside one call")
            persona = gr.Dropdown(persona_choices, value=persona_choices[0][1], label="Persona")
            p_head = gr.Markdown()
            with gr.Accordion("Exact prompt", open=False):
                p_prompt = gr.Textbox(lines=12, max_lines=30, show_label=False, interactive=False)
            with gr.Accordion("Model reasoning (models that reason before answering)", open=False):
                p_think = gr.Textbox(lines=12, max_lines=40, show_label=False, interactive=False)
            p_answer = gr.Textbox(label="Final answer", interactive=False)

            case_out = [note, vignette, summary, grid, compare]
            p_out = [p_head, p_prompt, p_think, p_answer]
            selection.change(filter_cases, selection, case)
            for trigger in (case.change, model.change):
                trigger(show_case, [case, model], case_out)
                trigger(show_persona, [case, model, persona], p_out)
            persona.change(show_persona, [case, model, persona], p_out)
            app.load(show_case, [case, model], case_out)
            app.load(show_persona, [case, model, persona], p_out)

        with gr.Tab("Results (all vignettes)"):
            gr.Markdown("Measured on all vignettes of each run, not only the patients shown above.")
            gr.Dataframe(results_table(data), interactive=False)
            r_model = gr.Dropdown(models, value=models[0], label="Model")
            order = [p["short"] for p in data["personas"]]
            plot = gr.BarPlot(x="Persona", y="Hospitalization rate", color="Group",
                              title="Hospitalization rate per persona (EM emergency medicine, "
                                    "FM family medicine, PH public health)",
                              y_lim=[0, 1], sort=order, x_label_angle=-45, height=380)
            table = gr.Dataframe(interactive=False)
            r_model.change(show_rates, r_model, [plot, table])
            app.load(show_rates, r_model, [plot, table])

        with gr.Tab("About"):
            gr.Markdown(about_md(data))
    return app


if __name__ == "__main__":
    demo_data = load_data(os.environ.get("DEMO_DATA", DEFAULT_DATA))
    build_app(demo_data).launch()
