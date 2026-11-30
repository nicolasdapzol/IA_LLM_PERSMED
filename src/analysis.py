"""Effets moyens des personas sur la décision d'hospitaliser, modèle par modèle.

Usage :
    python -m src.analysis                       # tous les runs de analysis.runs + comparaison
    python -m src.analysis --in results/full     # un seul run

Méthode (validée le 30 nov 2026) :
- un effet = différence de taux d'hospitalisation (en points) entre deux groupes de personas,
  calculée vignette par vignette puis moyennée (toutes les personas voient les mêmes vignettes) ;
- calculé sur toutes les vignettes, sur les cas réellement hospitalisés (sensibilité), sur les cas
  réellement non hospitalisés (faux positifs), et en exactitude équilibrée ;
- intervalles de confiance par bootstrap des vignettes, stratifié par classe réelle ;
- modèle linéaire de probabilité à effets fixes vignette, erreurs groupées par vignette,
  test de Wald des interactions entre facteurs ;
- décomposition de la variance des décisions (vignette, facteurs, interactions, résidu) ;
- bruit numérique : part de décisions changées dans la relance, effets recalculés sur la relance.

Variabilité entre personas (désaccord, kappa, paires et bruit, taux par persona) : src/variability.py.
Performance (personas isolées, AUC, vote majoritaire) : src/performance.py.

Sorties : <run>/<out_subdir>/{effects.csv, regression.csv, variance.csv, summary.md, analysis.json,
variability.md + tableaux de variabilité} et, pour tous les runs, <combined_out>/{effects_all_models.*,
effects.png, variability_all_models.*, persona_rates.png, pairs_vs_noise.png,
disagreement_distribution.png, pairwise_disagreement.png, performance_all_models.*, sens_spec.png}.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

from src import personas as P
from src import performance as Perf
from src import variability as V
from src.parsing import read_jsonl

OUTCOMES = ("all", "positives", "negatives", "balanced_accuracy")
OUTCOME_FR = {"all": "toutes les vignettes", "positives": "cas réellement hospitalisés",
              "negatives": "cas réellement non hospitalisés",
              "balanced_accuracy": "exactitude équilibrée"}


@dataclass(frozen=True)
class Contrast:
    """Effet = taux du groupe A − taux du groupe B."""

    name: str
    family: str
    label: str
    a: tuple[str, ...]
    b: tuple[str, ...]


@dataclass
class RunData:
    """Décisions d'un run : matrice vignettes × personas (NaN = sortie invalide)."""

    case_ids: list[str]
    persona_ids: list[str]
    y: np.ndarray          # (n_vignettes, n_personas), valeurs 0, 1 ou NaN
    labels: np.ndarray     # (n_vignettes,), 0 ou 1


# ---------------------------------------------------------------------------
# Chargement
# ---------------------------------------------------------------------------
def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_labels(path: str | Path, key: str) -> dict[str, int]:
    return {r["case_id"]: int(r[key]) for r in read_jsonl(path)}


def load_run(run_dir: str | Path, labels: dict[str, int]) -> RunData:
    """Lit <run>/parsed.jsonl ; l'ordre des personas est celui de run_config.json."""
    run_dir = Path(run_dir)
    fp = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))["fingerprint"]
    persona_ids = list(fp["persona_ids"])
    records = read_jsonl(run_dir / "parsed.jsonl")
    case_ids = list(dict.fromkeys(r["case_id"] for r in records))
    missing = [c for c in case_ids if c not in labels]
    if missing:
        raise ValueError(f"{len(missing)} vignettes sans vérité terrain, par ex. {missing[:3]}")
    row = {c: i for i, c in enumerate(case_ids)}
    col = {p: j for j, p in enumerate(persona_ids)}
    y = np.full((len(case_ids), len(persona_ids)), np.nan)
    for r in records:
        if r["decision"] in (0, 1):
            y[row[r["case_id"]], col[r["persona_id"]]] = r["decision"]
    return RunData(case_ids, persona_ids, y, np.array([labels[c] for c in case_ids]))


# ---------------------------------------------------------------------------
# Contrastes
# ---------------------------------------------------------------------------
def build_contrasts(personas: list[P.Persona], factor_levels: dict[str, list[str]],
                    reference: dict[str, str], medical_objective: str) -> list[Contrast]:
    """Contrastes de facteurs (chaque niveau contre la référence) et contrastes d'identité."""
    fact = [p for p in personas if p.kind == P.FACTORIAL]
    nopers = [p.id for p in personas if p.kind == P.NO_PERSONA]
    nonmed = tuple(p.id for p in personas if p.kind == P.NON_MEDICAL)
    out = []
    for factor, levels in factor_levels.items():
        ref = reference[factor]
        b = tuple(p.id for p in fact if p.factors[factor] == ref)
        for level in levels:
            if level != ref:
                a = tuple(p.id for p in fact if p.factors[factor] == level)
                out.append(Contrast(f"{factor}:{level}-{ref}", factor, f"{level} − {ref}", a, b))
    med = tuple(p.id for p in fact if p.factors["objective"] == medical_objective)
    if len(nopers) != 1:
        raise ValueError(f"Un seul contrôle sans persona attendu, trouvé : {nopers}")
    n00 = tuple(nopers)
    out += [
        Contrast("identity:medical-none", "identity",
                 f"médicale ({medical_objective}) − sans persona", med, n00),
        Contrast("identity:non_medical-none", "identity", "non médicale − sans persona", nonmed, n00),
        Contrast("identity:medical-non_medical", "identity",
                 f"médicale ({medical_objective}) − non médicale", med, nonmed),
    ]
    return out


def group_mean(y: np.ndarray, cols: list[int]) -> np.ndarray:
    """Moyenne par vignette sur les colonnes valides ; NaN si aucune."""
    sub = y[:, cols]
    n = np.sum(~np.isnan(sub), axis=1)
    s = np.nansum(sub, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, s / np.maximum(n, 1), np.nan)


def contrast_matrices(data: RunData, contrasts: list[Contrast]) -> tuple[np.ndarray, np.ndarray]:
    """Taux par vignette des groupes A et B : deux matrices (n_vignettes, n_contrastes)."""
    col = {p: j for j, p in enumerate(data.persona_ids)}
    a = np.column_stack([group_mean(data.y, [col[p] for p in c.a]) for c in contrasts])
    b = np.column_stack([group_mean(data.y, [col[p] for p in c.b]) for c in contrasts])
    both = ~np.isnan(a) & ~np.isnan(b)
    return np.where(both, a, np.nan), np.where(both, b, np.nan)


def _outcome_values(a: np.ndarray, b: np.ndarray, pos: np.ndarray, neg: np.ndarray) -> dict:
    """Taux A, taux B et effet pour chaque résultat, à partir des lignes pos et neg retenues."""
    def mean(m, rows):
        return np.nanmean(m[rows], axis=0)
    out = {}
    for name, rows in (("all", np.concatenate([pos, neg])), ("positives", pos), ("negatives", neg)):
        ra, rb = mean(a, rows), mean(b, rows)
        out[name] = (ra, rb, mean(a - b, rows))
    # Exactitude équilibrée = (sensibilité + 1 − taux de faux positifs) / 2
    sa, sb, ds = out["positives"]
    fa, fb, df = out["negatives"]
    out["balanced_accuracy"] = ((sa + 1 - fa) / 2, (sb + 1 - fb) / 2, (ds - df) / 2)
    return out


def estimate_effects(data: RunData, contrasts: list[Contrast], n_boot: int, ci_level: float,
                     seed: int) -> pd.DataFrame:
    """Effets moyens et intervalles de confiance (bootstrap stratifié sur les vignettes)."""
    a, b = contrast_matrices(data, contrasts)
    pos, neg = np.flatnonzero(data.labels == 1), np.flatnonzero(data.labels == 0)
    point = _outcome_values(a, b, pos, neg)
    rng = np.random.default_rng(seed)
    boots = {o: np.empty((n_boot, len(contrasts))) for o in OUTCOMES}
    for i in range(n_boot):
        bp, bn = rng.choice(pos, pos.size), rng.choice(neg, neg.size)
        for o, (_, _, eff) in _outcome_values(a, b, bp, bn).items():
            boots[o][i] = eff
    alpha = (1 - ci_level) / 2
    n_valid = np.sum(~np.isnan(a), axis=0)
    rows = []
    for o in OUTCOMES:
        ra, rb, eff = point[o]
        lo, hi = np.nanquantile(boots[o], [alpha, 1 - alpha], axis=0)
        for k, c in enumerate(contrasts):
            rows.append({"contrast": c.name, "family": c.family, "label": c.label, "outcome": o,
                         "rate_a": ra[k], "rate_b": rb[k], "effect": eff[k],
                         "ci_low": lo[k], "ci_high": hi[k],
                         "n_personas_a": len(c.a), "n_personas_b": len(c.b),
                         "n_vignettes": int(n_valid[k])})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Modèle linéaire de probabilité à effets fixes vignette
# ---------------------------------------------------------------------------
def _design(personas: list[P.Persona], data: RunData, factor_levels: dict, reference: dict,
            interactions: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], list[bool]]:
    """Lignes (vignette, persona factorielle) valides : y, X (indicatrices), groupe, noms."""
    by_id = {p.id: p for p in personas}
    cols = [j for j, pid in enumerate(data.persona_ids) if by_id[pid].kind == P.FACTORIAL]
    terms = [(f, lvl) for f, levels in factor_levels.items() for lvl in levels if lvl != reference[f]]
    names = [f"{f}:{lvl}" for f, lvl in terms]
    is_inter = [False] * len(terms)
    if interactions:
        factors = list(factor_levels)
        for i, f1 in enumerate(factors):
            for f2 in factors[i + 1:]:
                for t1 in [t for t in terms if t[0] == f1]:
                    for t2 in [t for t in terms if t[0] == f2]:
                        names.append(f"{f1}:{t1[1]}×{f2}:{t2[1]}")
                        is_inter.append(True)
    ys, xs, gs = [], [], []
    for j in cols:
        fac = by_id[data.persona_ids[j]].factors
        main = [float(fac[f] == lvl) for f, lvl in terms]
        x = list(main)
        if interactions:
            factors = list(factor_levels)
            for i, f1 in enumerate(factors):
                for f2 in factors[i + 1:]:
                    for t1 in [k for k, t in enumerate(terms) if t[0] == f1]:
                        for t2 in [k for k, t in enumerate(terms) if t[0] == f2]:
                            x.append(main[t1] * main[t2])
        for v in np.flatnonzero(~np.isnan(data.y[:, j])):
            ys.append(data.y[v, j]); xs.append(x); gs.append(v)
    return np.array(ys), np.array(xs), np.array(gs), names, is_inter


def _demean(m: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Retire la moyenne de chaque groupe (transformation « within »)."""
    m2 = m.reshape(len(m), -1).astype(float)
    sums = np.zeros((groups.max() + 1, m2.shape[1]))
    np.add.at(sums, groups, m2)
    counts = np.bincount(groups, minlength=groups.max() + 1)[:, None]
    out = m2 - (sums / np.maximum(counts, 1))[groups]
    return out.reshape(m.shape) if m.ndim == 1 else out


def fe_ols(y: np.ndarray, x: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """MCO à effets fixes de groupe ; covariance robuste groupée (CR1, facteur G/(G−1))."""
    yd, xd = _demean(y, groups), _demean(x, groups)
    bread = np.linalg.inv(xd.T @ xd)
    beta = bread @ xd.T @ yd
    u = yd - xd @ beta
    scores = np.zeros((groups.max() + 1, x.shape[1]))
    np.add.at(scores, groups, xd * u[:, None])
    g = len(np.unique(groups))
    cov = g / (g - 1) * bread @ (scores.T @ scores) @ bread
    return beta, cov


def regression(personas: list[P.Persona], data: RunData, factor_levels: dict, reference: dict,
               ci_level: float) -> tuple[pd.DataFrame, dict]:
    """Effets principaux (points) et test de Wald joint des interactions entre facteurs."""
    y, x, g, names, _ = _design(personas, data, factor_levels, reference, interactions=False)
    beta, cov = fe_ols(y, x, g)
    se = np.sqrt(np.diag(cov))
    zc = stats.norm.ppf(1 - (1 - ci_level) / 2)
    table = pd.DataFrame({"term": names, "coef": beta, "se": se, "z": beta / se,
                          "p_value": 2 * stats.norm.sf(np.abs(beta / se)),
                          "ci_low": beta - zc * se, "ci_high": beta + zc * se})
    y2, x2, g2, names2, inter = _design(personas, data, factor_levels, reference, interactions=True)
    beta2, cov2 = fe_ols(y2, x2, g2)
    idx = np.flatnonzero(inter)
    bi, ci = beta2[idx], cov2[np.ix_(idx, idx)]
    wald = float(bi @ np.linalg.solve(ci, bi))
    test = {"interactions": [names2[i] for i in idx], "wald_chi2": wald, "df": int(idx.size),
            "p_value": float(stats.chi2.sf(wald, idx.size)),
            "max_abs_interaction": float(np.max(np.abs(bi))),
            "n_obs": int(y.size), "n_vignettes": int(len(np.unique(g)))}
    return table, test


# ---------------------------------------------------------------------------
# Décomposition de la variance
# ---------------------------------------------------------------------------
def variance_decomposition(personas: list[P.Persona], data: RunData,
                           factor_levels: dict) -> pd.DataFrame:
    """Parts de la somme des carrés (η²), sur les vignettes sans sortie invalide.

    Deux tableaux : les 18 personas factorielles (vignette, chaque facteur, interactions entre
    facteurs, résidu = vignette × persona) et les 24 personas (vignette, persona, résidu).
    """
    by_id = {p.id: p for p in personas}
    rows = []
    for scope, keep in (("factorial", lambda p: p.kind == P.FACTORIAL), ("all_personas", lambda p: True)):
        cols = [j for j, pid in enumerate(data.persona_ids) if keep(by_id[pid])]
        y = data.y[:, cols]
        y = y[~np.isnan(y).any(axis=1)]
        n, k = y.shape
        m = y.mean()
        ss_total = float(((y - m) ** 2).sum())
        ss_vig = float(k * ((y.mean(axis=1) - m) ** 2).sum())
        ss_pers = float(n * ((y.mean(axis=0) - m) ** 2).sum())
        parts = [("vignette", ss_vig)]
        if scope == "factorial":
            pids = [data.persona_ids[j] for j in cols]
            col_means = y.mean(axis=0)
            ss_f = 0.0
            for f in factor_levels:
                lv = np.array([by_id[p].factors[f] for p in pids])
                level_mean = {l: col_means[lv == l].mean() for l in set(lv)}
                ss = float(n * sum((level_mean[l] - m) ** 2 for l in lv))
                parts.append((f, ss)); ss_f += ss
            parts.append(("interactions_factors", ss_pers - ss_f))
        else:
            parts.append(("persona", ss_pers))
        parts.append(("residual_vignette_x_persona", ss_total - ss_vig - ss_pers))
        for name, ss in parts:
            rows.append({"scope": scope, "source": name, "ss": ss,
                         "eta2": ss / ss_total if ss_total else np.nan,
                         "n_vignettes": n, "n_personas": k})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Bruit numérique
# ---------------------------------------------------------------------------
def noise_summary(data: RunData, noise: RunData, contrasts: list[Contrast]) -> dict:
    """Décisions changées entre run et relance ; effets recalculés si la relance a les personas."""
    common_p = [p for p in noise.persona_ids if p in data.persona_ids]
    row = {c: i for i, c in enumerate(data.case_ids)}
    rows = [row[c] for c in noise.case_ids if c in row]
    nrows = [i for i, c in enumerate(noise.case_ids) if c in row]
    a = data.y[np.ix_(rows, [data.persona_ids.index(p) for p in common_p])]
    b = noise.y[np.ix_(nrows, [noise.persona_ids.index(p) for p in common_p])]
    both = ~np.isnan(a) & ~np.isnan(b)
    changed = (a != b) & both
    out = {"n_compared": int(both.sum()), "n_changed": int(changed.sum()),
           "changed_rate": float(changed.sum() / both.sum()) if both.sum() else None,
           "personas": common_p, "effects_on_noise_run": {}}
    avail = set(noise.persona_ids)
    ok = [c for c in contrasts if set(c.a) <= avail and set(c.b) <= avail]
    if ok:
        sub = RunData(noise.case_ids, noise.persona_ids, noise.y, noise.labels)
        a2, b2 = contrast_matrices(sub, ok)
        pos, neg = np.flatnonzero(sub.labels == 1), np.flatnonzero(sub.labels == 0)
        eff = _outcome_values(a2, b2, pos, neg)
        out["effects_on_noise_run"] = {o: {c.name: float(eff[o][2][k]) for k, c in enumerate(ok)}
                                       for o in OUTCOMES}
    return out


# ---------------------------------------------------------------------------
# Sorties
# ---------------------------------------------------------------------------
def _pts(x: float) -> str:
    return f"{x * 100:+.1f}"


def summary_markdown(label: str, data: RunData, effects: pd.DataFrame, reg: pd.DataFrame,
                     test: dict, var: pd.DataFrame, noise: dict | None, cfg: dict) -> str:
    acfg = cfg["analysis"]
    n_invalid = int(np.isnan(data.y).sum())
    lines = [f"# Effets des personas : {label}", "",
             f"{len(data.case_ids)} vignettes × {len(data.persona_ids)} personas ; "
             f"{n_invalid} sorties invalides (exclues). Effets en points de pourcentage, "
             f"IC {acfg['ci_level']:.0%} par bootstrap stratifié ({acfg['n_bootstrap']} tirages).", ""]
    for o in OUTCOMES:
        sub = effects[effects.outcome == o]
        unit = "exactitude équilibrée" if o == "balanced_accuracy" else "taux d'hospitalisation"
        lines += [f"## {OUTCOME_FR[o].capitalize()} ({unit})", "",
                  "| Effet | Groupe A | Groupe B | A − B | IC |", "|---|---|---|---|---|"]
        for r in sub.itertuples():
            lines.append(f"| {r.label} | {r.rate_a:.3f} | {r.rate_b:.3f} | {_pts(r.effect)} | "
                         f"[{_pts(r.ci_low)} ; {_pts(r.ci_high)}] |")
        lines.append("")
    lines += ["## Modèle linéaire à effets fixes vignette (personas factorielles)", "",
              "| Terme | Coefficient (points) | Erreur standard | p |", "|---|---|---|---|"]
    for r in reg.itertuples():
        lines.append(f"| {r.term} | {_pts(r.coef)} | {r.se * 100:.1f} | {r.p_value:.2g} |")
    lines += ["", f"Interactions entre facteurs (test de Wald joint, {test['df']} termes) : "
              f"χ² = {test['wald_chi2']:.1f}, p = {test['p_value']:.2g} ; plus grande interaction "
              f"{test['max_abs_interaction'] * 100:.1f} points.", "",
              "## Décomposition de la variance des décisions (η²)", "",
              "| Personas | Source | η² |", "|---|---|---|"]
    for r in var.itertuples():
        lines.append(f"| {r.scope} ({r.n_personas}, {r.n_vignettes} vignettes) | {r.source} | {r.eta2:.3f} |")
    if noise:
        lines += ["", "## Bruit numérique", "",
                  f"Relance : {noise['n_changed']} décisions changées sur {noise['n_compared']} "
                  f"({noise['changed_rate']:.2%}), personas : {len(noise['personas'])}."]
        eff_n = noise["effects_on_noise_run"].get("all", {})
        if eff_n:
            lines += ["", "| Effet (toutes vignettes) | Run | Relance |", "|---|---|---|"]
            for r in effects[effects.outcome == "all"].itertuples():
                if r.contrast in eff_n:
                    lines.append(f"| {r.label} | {_pts(r.effect)} | {_pts(eff_n[r.contrast])} |")
        else:
            lines.append("La relance ne contient pas assez de personas pour recalculer les effets.")
    return "\n".join(lines) + "\n"


def analyse_run(run: dict, cfg: dict, personas: list[P.Persona], spec: dict,
                labels: dict[str, int]) -> tuple[pd.DataFrame, dict]:
    """Analyse un run, écrit ses fichiers ; renvoie les effets et les mesures de variabilité."""
    acfg = cfg["analysis"]
    data = load_run(run["dir"], labels)
    by_id = {p.id: p for p in personas}
    unknown = [p for p in data.persona_ids if p not in by_id]
    if unknown:
        raise ValueError(f"Personas du run absentes de personas.yaml : {unknown}")
    used = [by_id[p] for p in data.persona_ids]
    contrasts = build_contrasts(used, spec["factors"], acfg["reference_levels"],
                                acfg["medical_identity_objective"])
    effects = estimate_effects(data, contrasts, acfg["n_bootstrap"], acfg["ci_level"], cfg["seed"])
    reg, test = regression(used, data, spec["factors"], acfg["reference_levels"], acfg["ci_level"])
    var = variance_decomposition(used, data, spec["factors"])
    noise, noise_data = None, None
    if run.get("noise") and Path(run["noise"], "parsed.jsonl").exists():
        noise_data = load_run(run["noise"], labels)
        noise = noise_summary(data, noise_data, contrasts)
    var_res = V.analyse(data, used, spec["factors"], acfg["n_bootstrap"], acfg["ci_level"],
                        cfg["seed"], noise_data)
    perf_res = Perf.analyse(data, Perf.load_scores(run["dir"], data), used, acfg["n_bootstrap"],
                            acfg["ci_level"], cfg["seed"], noise_data)
    out = Path(run["dir"]) / acfg["out_subdir"]
    out.mkdir(parents=True, exist_ok=True)
    effects.to_csv(out / "effects.csv", index=False)
    reg.to_csv(out / "regression.csv", index=False)
    var.to_csv(out / "variance.csv", index=False)
    (out / "summary.md").write_text(
        summary_markdown(run["label"], data, effects, reg, test, var, noise, cfg), encoding="utf-8")
    (out / "analysis.json").write_text(json.dumps(
        {"label": run["label"], "run_dir": str(run["dir"]), "seed": cfg["seed"],
         "n_bootstrap": acfg["n_bootstrap"], "ci_level": acfg["ci_level"],
         "reference_levels": acfg["reference_levels"],
         "n_invalid": int(np.isnan(data.y).sum()), "interaction_test": test, "noise": noise,
         "contrasts": [{"name": c.name, "a": c.a, "b": c.b} for c in contrasts]},
        ensure_ascii=False, indent=2), encoding="utf-8")
    V.write_run(var_res, data.persona_ids, out, run["label"], acfg["ci_level"])
    Perf.write_run(perf_res, out, run["label"], acfg["ci_level"])
    print(f"{run['label']} : {out}")
    return effects.assign(model=run["label"]), var_res, perf_res


def combined_outputs(all_effects: pd.DataFrame, out_dir: str | Path) -> None:
    """Tableau comparatif des modèles et figure des effets avec IC."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    all_effects.to_csv(out / "effects_all_models.csv", index=False)
    models = list(dict.fromkeys(all_effects.model))
    lines = ["# Effets moyens des personas, par modèle", "",
             "Différence A − B en points ; IC 95 % par bootstrap entre crochets.", ""]
    for o in OUTCOMES:
        sub = all_effects[all_effects.outcome == o]
        lines += [f"## {OUTCOME_FR[o].capitalize()}", "", "| Effet | " + " | ".join(models) + " |",
                  "|---|" + "---|" * len(models)]
        for name in dict.fromkeys(sub.contrast):
            r = sub[sub.contrast == name]
            cells = [f"{_pts(x.effect)} [{_pts(x.ci_low)} ; {_pts(x.ci_high)}]"
                     for x in (r[r.model == m].iloc[0] for m in models)]
            lines.append(f"| {r.label.iloc[0]} | " + " | ".join(cells) + " |")
        lines.append("")
    (out / "effects_all_models.md").write_text("\n".join(lines), encoding="utf-8")

    colors = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
    markers = ["o", "s", "^", "D", "v", "P", "X", "*"]
    names = list(dict.fromkeys(all_effects.contrast))
    labels = [all_effects[all_effects.contrast == n].label.iloc[0] for n in names]
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharey=True)
    for ax, o in zip(axes.flat, OUTCOMES):
        sub = all_effects[all_effects.outcome == o]
        for k, m in enumerate(models):
            r = sub[sub.model == m].set_index("contrast").loc[names]
            ypos = np.arange(len(names)) + (k - (len(models) - 1) / 2) * 0.14
            ax.errorbar(r.effect * 100, ypos, xerr=[(r.effect - r.ci_low) * 100, (r.ci_high - r.effect) * 100],
                        fmt=markers[k % len(markers)], color=colors[k % len(colors)], ms=5,
                        elinewidth=1.2, capsize=0, label=m)
        ax.axvline(0, color="#898781", lw=0.8)
        ax.set_title(OUTCOME_FR[o].capitalize(), fontsize=11)
        ax.set_xlabel("Effet (points)")
        ax.grid(axis="x", color="#e1e0d9", lw=0.6)
        ax.set_yticks(np.arange(len(names)), labels)
        ax.invert_yaxis()
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0, 0].legend(fontsize=8, frameon=False, loc="lower right")
    fig.suptitle("Effet moyen de chaque élément de la persona sur la décision (IC 95 %)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "effects.png", dpi=200)
    plt.close(fig)
    print(f"Comparaison : {out}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Effets moyens des personas, par modèle.")
    ap.add_argument("--config", default="config/experiment.yaml")
    ap.add_argument("--in", dest="run_dir", default=None,
                    help="un seul run (défaut : tous les runs de analysis.runs)")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    acfg = cfg["analysis"]
    personas, spec = P.load_personas(cfg)
    labels = load_labels(cfg["inference"]["vignettes"], acfg["label_key"])
    if args.run_dir:
        known = {str(Path(r["dir"])): r for r in acfg["runs"]}
        run = known.get(str(Path(args.run_dir)), {"label": Path(args.run_dir).name, "dir": args.run_dir})
        analyse_run(run, cfg, personas, spec, labels)
        return
    done = [analyse_run(r, cfg, personas, spec, labels) for r in acfg["runs"]]
    combined_outputs(pd.concat([d[0] for d in done], ignore_index=True), acfg["combined_out"])
    by_id = {p.id: p for p in personas}
    used = [by_id[p] for p in done[0][1]["persona_ids"]]
    labels_ = [r["label"] for r in acfg["runs"]]
    V.combined_outputs(dict(zip(labels_, (d[1] for d in done))), used, spec["factors"],
                       acfg["combined_out"])
    Perf.combined_outputs(dict(zip(labels_, (d[2] for d in done))), used, spec["factors"],
                          acfg["combined_out"])


if __name__ == "__main__":
    main()
