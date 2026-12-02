"""Prépare les données de la démo à partir des runs déjà calculés (aucun appel au modèle).

Usage :
    python -m demo.export --config config/demo.yaml

Lit, pour chaque run de `analysis.runs` (config/experiment.yaml) : run_config.json, raw.jsonl
(prompt exact, sortie brute) et parsed.jsonl (décision, score). Écrit un seul fichier JSON
(`out` de config/demo.yaml) qui contient :
- un sous-ensemble de vignettes (voir `selection`) avec, pour chaque modèle et chaque persona,
  la décision, le score p(hospitaliser), le statut de parsing et la sortie brute ;
- des résumés calculés sur toutes les vignettes de chaque run (taux par persona, vote, kappa).

Les prompts ne sont pas recopiés : la démo les reconstruit (texte de persona + consigne) et
l'export vérifie que la reconstruction est identique au prompt enregistré dans raw.jsonl.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np

from src import analysis as A
from src import performance as Perf
from src import personas as P
from src import variability as V
from src.parsing import OK_STATUSES, read_jsonl, split_thinking

FORMAT_VERSION = 1


# ---------------------------------------------------------------------------
# Chargement
# ---------------------------------------------------------------------------
def load_run_records(run_dir: Path) -> tuple[dict, dict[tuple[str, str], dict]]:
    """(empreinte du run, {(case_id, persona_id): enregistrement brut + parsé})."""
    fp = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))["fingerprint"]
    raw = {(r["case_id"], r["persona_id"]): r for r in read_jsonl(run_dir / "raw.jsonl")}
    merged = {}
    for r in read_jsonl(run_dir / "parsed.jsonl"):
        key = (r["case_id"], r["persona_id"])
        if key not in raw:
            raise ValueError(f"{run_dir} : {key} dans parsed.jsonl mais pas dans raw.jsonl")
        merged[key] = {**raw[key], **r}
    return fp, merged


# ---------------------------------------------------------------------------
# Sélection des vignettes
# ---------------------------------------------------------------------------
def select_cases(case_ids: list[str], labels: np.ndarray, mean_disagreement: np.ndarray,
                 n_divisive: int, n_random: int, seed: int) -> list[tuple[str, str]]:
    """Par classe : les n_divisive vignettes au plus fort désaccord moyen, puis n_random au hasard
    parmi les autres. Renvoie [(case_id, raison)] dans l'ordre du fichier."""
    rng = np.random.default_rng(seed)
    chosen: dict[str, str] = {}
    for cls in (1, 0):
        idx = np.flatnonzero(labels == cls)
        if len(idx) < n_divisive + n_random:
            raise ValueError(f"Classe {cls} : {len(idx)} vignettes, {n_divisive + n_random} demandées")
        # Tri stable : à désaccord égal, l'ordre du fichier départage.
        order = idx[np.argsort(-mean_disagreement[idx], kind="stable")]
        for i in order[:n_divisive]:
            chosen[case_ids[i]] = "divisive"
        rest = np.sort(order[n_divisive:])
        for i in rng.choice(rest, size=n_random, replace=False):
            chosen[case_ids[i]] = "random"
    return [(c, chosen[c]) for c in case_ids if c in chosen]


# ---------------------------------------------------------------------------
# Résumés sur tout le run
# ---------------------------------------------------------------------------
def _r(x: float, d: int = 4) -> float | None:
    return None if x is None or np.isnan(x) else round(float(x), d)


def run_summary(data: A.RunData, n_invalid: int) -> dict:
    """Mesures du rapport, recalculées avec les fonctions de src/ (sans intervalles)."""
    y = data.y
    vote, _, ties = Perf.majority_vote(y)
    v_sens, v_spec, v_ba = Perf.rates(vote, data.labels)
    sens, spec, ba = Perf.rates(y, data.labels)
    dis = V.vignette_disagreement(y)
    return {
        "n_vignettes": len(data.case_ids),
        "n_positives": int((data.labels == 1).sum()),
        "n_calls": int(y.size),
        "n_invalid": int(n_invalid),
        "hospitalization_rate": _r(np.nanmean(y)),
        "mean_disagreement": _r(dis.disagreement.mean()),
        "fleiss_kappa": _r(V.fleiss_kappa(y)),
        "vote": {"sensitivity": _r(v_sens[0]), "specificity": _r(v_spec[0]),
                 "balanced_accuracy": _r(v_ba[0]), "n_ties": int(ties.sum())},
        "personas": {
            pid: {"rate": _r(np.nanmean(y[:, j])), "sensitivity": _r(sens[j]),
                  "specificity": _r(spec[j]), "balanced_accuracy": _r(ba[j]),
                  "n_invalid": int(np.isnan(y[:, j]).sum())}
            for j, pid in enumerate(data.persona_ids)
        },
    }


# ---------------------------------------------------------------------------
# Construction du fichier de la démo
# ---------------------------------------------------------------------------
def persona_entry(p: P.Persona, labels: dict) -> dict:
    """Description affichable d'une persona (libellés anglais de config/demo.yaml)."""
    keys = ("experience", "specialty", "objective")
    if p.kind == P.FACTORIAL:
        f = p.factors
        label = " · ".join(labels[k][f[k]] for k in keys)
        short = "-".join(labels["short"][k][f[k]] for k in keys)
    elif p.kind == P.NO_PERSONA:
        label, short = labels["no_persona"], labels["short"]["no_persona"]
    else:
        label, short = f"{labels['non_medical']}: {p.role}", p.role
    return {"id": p.id, "kind": p.kind, "factors": dict(p.factors), "role": p.role,
            "text": p.text, "label": label, "short": short}


def build_demo_data(demo_cfg: dict, exp_cfg: dict) -> dict:
    """Assemble tout le contenu de la démo ; lève une erreur si les runs sont incohérents."""
    personas, spec = P.load_personas(exp_cfg)
    persona_ids = [p.id for p in personas]
    by_id = {p.id: p for p in personas}
    vignettes = {r["case_id"]: r for r in read_jsonl(exp_cfg["inference"]["vignettes"])}
    label_key = exp_cfg["analysis"]["label_key"]
    labels_all = {c: int(r[label_key]) for c, r in vignettes.items()}

    runs, models = [], []
    for run in exp_cfg["analysis"]["runs"]:
        run_dir = Path(run["dir"])
        fp, records = load_run_records(run_dir)
        if fp["persona_ids"] != persona_ids:
            raise ValueError(f"{run_dir} : personas différentes de config/personas.yaml")
        data = A.load_run(run_dir, labels_all)
        n_invalid = sum(r["parse_status"] not in OK_STATUSES for r in records.values())
        runs.append((run, fp, records, data))
        models.append({"label": run["label"], "model_id": fp["model"]["id"],
                       "revision": fp["model"].get("revision"),
                       "mode": fp["generation"].get("mode"),
                       "summary": run_summary(data, n_invalid)})

    case_ids = runs[0][3].case_ids
    if any(r[3].case_ids != case_ids for r in runs):
        raise ValueError("Les runs n'ont pas les mêmes vignettes dans le même ordre")
    labels = runs[0][3].labels
    mean_dis = np.mean([V.vignette_disagreement(r[3].y).disagreement.to_numpy() for r in runs], axis=0)
    sel = demo_cfg["selection"]
    selected = select_cases(case_ids, labels, mean_dis, sel["n_divisive_per_class"],
                            sel["n_random_per_class"], exp_cfg["seed"])

    cases = []
    for case_id, reason in selected:
        v = vignettes[case_id]
        outputs = {}
        for run, fp, records, _ in runs:
            start, end = fp["thinking_markers"]
            per_persona = {}
            for pid in persona_ids:
                rec = records.get((case_id, pid))
                if rec is None:
                    raise ValueError(f"{run['dir']} : sortie manquante pour {case_id} × {pid}")
                expected = P.build_prompt(by_id[pid], v["vignette"], spec)
                if rec["prompt"] != expected:
                    raise ValueError(f"{run['dir']} : prompt enregistré ≠ prompt reconstruit "
                                     f"({case_id} × {pid})")
                thinking, answer = split_thinking(rec["output"], start, end)
                per_persona[pid] = {"decision": rec["decision"], "p": _r(rec["p_hospitalize"]),
                                    "status": rec["parse_status"], "thinking": thinking,
                                    "answer": answer}
            outputs[run["label"]] = per_persona
        cases.append({"case_id": case_id, "label": int(v[label_key]), "selection": reason,
                      "mean_disagreement": _r(float(mean_dis[case_ids.index(case_id)])),
                      "vignette": v["vignette"], "outputs": outputs})

    return {
        "format_version": FORMAT_VERSION,
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "labels": demo_cfg["labels"],
        "selection": {**sel, "seed": exp_cfg["seed"]},
        "prompt": {"task_prompt": spec["task_prompt"],
                   "vignette_placeholder": spec["vignette_placeholder"],
                   "separator": spec["persona_task_separator"]},
        "personas": [persona_entry(p, demo_cfg["labels"]) for p in personas],
        "models": models,
        "cases": cases,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="config/demo.yaml")
    args = ap.parse_args(argv)
    demo_cfg = A.load_config(args.config)
    exp_cfg = A.load_config(demo_cfg["experiment_config"])
    out = Path(demo_cfg["out"])
    content = build_demo_data(demo_cfg, exp_cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(content, ensure_ascii=False), encoding="utf-8")
    n = len(content["cases"])
    print(f"{out} : {n} vignettes × {len(content['personas'])} personas × "
          f"{len(content['models'])} modèles ({out.stat().st_size / 1e6:.1f} Mo)")


if __name__ == "__main__":
    main()
