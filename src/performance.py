"""Performance des personas, isolées et en vote majoritaire (étape 5, partie B).

Appelé par src/analysis.py (`python -m src.analysis`).

Mesures (validées le 30 nov 2026) :
- B1 sensibilité, spécificité, exactitude équilibrée de chaque persona (sorties invalides exclues) ;
- B2 AUC de chaque persona à partir du score continu p(hospitalize) enregistré ;
- B3 vote majoritaire sur les personas valides de chaque vignette, égalité → « hospitaliser »
  (égalités comptées) ; AUC de p = part des personas qui hospitalisent ; comparaison avec
  « sans persona », la persona moyenne, médiane et la meilleure (choisie sur les mêmes données,
  donc optimiste) ;
- B4 mêmes mesures sur la relance de bruit numérique (personas disponibles ; vote si complète).
IC par bootstrap des vignettes stratifié par classe (src.variability.Boot).
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from src import personas as P
from src.parsing import read_jsonl
from src.variability import COLORS, CONTROL_GRAY, LEVEL_FR, Boot, _f, _style

if TYPE_CHECKING:
    from src.analysis import RunData


# ---------------------------------------------------------------------------
# Chargement du score continu
# ---------------------------------------------------------------------------
def load_scores(run_dir: str | Path, data: "RunData") -> np.ndarray:
    """Matrice vignettes × personas de p(hospitalize), NaN si absent, alignée sur data."""
    row = {c: i for i, c in enumerate(data.case_ids)}
    col = {p: j for j, p in enumerate(data.persona_ids)}
    s = np.full(data.y.shape, np.nan)
    for r in read_jsonl(Path(run_dir) / "parsed.jsonl"):
        if r.get("p_hospitalize") is not None and r["case_id"] in row and r["persona_id"] in col:
            s[row[r["case_id"]], col[r["persona_id"]]] = r["p_hospitalize"]
    return s


# ---------------------------------------------------------------------------
# Métriques
# ---------------------------------------------------------------------------
def rates(y: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sensibilité, spécificité et exactitude équilibrée par colonne (NaN exclus)."""
    y = np.atleast_2d(y.T).T
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sens = np.nanmean(y[labels == 1], axis=0)
        spec = 1 - np.nanmean(y[labels == 0], axis=0)
    return sens, spec, (sens + spec) / 2


def auc(score: np.ndarray, labels: np.ndarray) -> float:
    """AUC (Mann-Whitney, ex aequo comptés pour moitié) sur les scores non NaN."""
    ok = ~np.isnan(score)
    s, l = score[ok], labels[ok]
    n1, n0 = int((l == 1).sum()), int((l == 0).sum())
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(s)
    return float((r[l == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def majority_vote(y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vote sur les personas valides ; égalité → hospitaliser. Renvoie (vote, p, égalité)."""
    k = np.sum(~np.isnan(y), axis=1)
    s = np.nansum(y, axis=1)
    if (k == 0).any():
        raise ValueError("Vignette sans aucune décision valide")
    return (2 * s >= k).astype(float), s / k, 2 * s == k


def _boot_stat(boot: Boot, fn, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimation et IC d'une statistique fn(rows) -> vecteur, rééchantillonnée sur les vignettes."""
    rows, idx = boot.rows("all")
    point = np.asarray(fn(rows))
    boots = np.stack([np.asarray(fn(r)) for r in idx])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lo, hi = np.nanquantile(boots, [boot.alpha, 1 - boot.alpha], axis=0)
    return point, lo, hi


def persona_performance(data: "RunData", scores: np.ndarray, personas: list[P.Persona],
                        boot: Boot) -> pd.DataFrame:
    """B1 + B2 : une ligne par persona, avec IC bootstrap."""
    y, lab = data.y, data.labels
    m = _boot_stat(boot, lambda r: np.concatenate(rates(y[r], lab[r])), lab)
    a = _boot_stat(boot, lambda r: [auc(scores[r, j], lab[r]) for j in range(y.shape[1])], lab)
    k = y.shape[1]
    rows = []
    for j, p in enumerate(personas):
        r = {"persona_id": p.id, "kind": p.kind,
             **{f: p.factors.get(f, "") for f in ("experience", "specialty", "objective")},
             "n_valid": int(np.sum(~np.isnan(y[:, j]))), "n_invalid": int(np.sum(np.isnan(y[:, j]))),
             "n_score": int(np.sum(~np.isnan(scores[:, j]))),
             "share_extreme_score": float(np.nanmean((scores[:, j] < 0.01) | (scores[:, j] > 0.99)))}
        for t, name in enumerate(("sensitivity", "specificity", "balanced_accuracy")):
            r[name] = m[0][t * k + j]
            r[f"{name}_ci_low"], r[f"{name}_ci_high"] = m[1][t * k + j], m[2][t * k + j]
        r["auc"], r["auc_ci_low"], r["auc_ci_high"] = a[0][j], a[1][j], a[2][j]
        rows.append(r)
    return pd.DataFrame(rows)


def vote_performance(data: "RunData", personas: list[P.Persona], perf: pd.DataFrame,
                     boot: Boot) -> dict:
    """B3 : vote majoritaire, AUC de p, comparaisons appariées (bootstrap) aux personas."""
    y, lab = data.y, data.labels
    vote, p, tie = majority_vote(y)
    n00 = next(j for j, q in enumerate(personas) if q.kind == P.NO_PERSONA)
    best = int(perf.balanced_accuracy.to_numpy().argmax())

    def stats(r):
        vs, vsp, vba = rates(vote[r], lab[r])
        _, _, ba = rates(y[r], lab[r])
        return [vs[0], vsp[0], vba[0], auc(p[r], lab[r]), vba[0] - ba[n00], vba[0] - np.mean(ba),
                vba[0] - np.median(ba), vba[0] - ba[best]]
    names = ["sensitivity", "specificity", "balanced_accuracy", "auc_share",
             "ba_minus_none", "ba_minus_mean_persona", "ba_minus_median_persona", "ba_minus_best_persona"]
    pt, lo, hi = _boot_stat(boot, stats, lab)
    ba = perf.balanced_accuracy
    out = {"n_vignettes": int(len(lab)), "n_ties": int(tie.sum()),
           "n_ties_positives": int(tie[lab == 1].sum()), "n_ties_negatives": int(tie[lab == 0].sum()),
           "n_vignettes_with_invalid": int(np.isnan(y).any(axis=1).sum()),
           "best_persona": personas[best].id,
           "n_personas_ba_ge_vote": int((ba >= pt[2]).sum()),
           "mean_persona_ba": float(ba.mean()), "median_persona_ba": float(ba.median())}
    for k, n in enumerate(names):
        out[n], out[f"{n}_ci_low"], out[f"{n}_ci_high"] = float(pt[k]), float(lo[k]), float(hi[k])
    return out


def noise_performance(data: "RunData", noise: "RunData", personas: list[P.Persona],
                      perf: pd.DataFrame) -> dict:
    """B4 : performance par persona et vote recalculés sur la relance de bruit numérique."""
    common = [p for p in data.persona_ids if p in noise.persona_ids]
    row = {c: i for i, c in enumerate(noise.case_ids)}
    rows = [row[c] for c in data.case_ids]
    ny = noise.y[np.ix_(rows, [noise.persona_ids.index(p) for p in common])]
    _, _, ba_n = rates(ny, data.labels)
    ref = perf.set_index("persona_id").balanced_accuracy
    delta = {p: float(ba_n[k] - ref[p]) for k, p in enumerate(common)}
    out = {"personas": common, "ba_delta_by_persona": delta,
           "max_abs_ba_delta": float(np.max(np.abs(list(delta.values())))), "vote": None}
    if common == list(data.persona_ids):
        vote, _, tie = majority_vote(ny)
        vs, vsp, vba = rates(vote, data.labels)
        out["vote"] = {"sensitivity": float(vs[0]), "specificity": float(vsp[0]),
                       "balanced_accuracy": float(vba[0]), "n_ties": int(tie.sum())}
    return out


# ---------------------------------------------------------------------------
# Point d'entrée pour un run
# ---------------------------------------------------------------------------
def analyse(data: "RunData", scores: np.ndarray, personas: list[P.Persona], n_boot: int,
            ci_level: float, seed: int, noise: "RunData | None") -> dict:
    boot = Boot.make(data.labels, n_boot, ci_level, seed)
    perf = persona_performance(data, scores, personas, boot)
    return {"persona_ids": list(data.persona_ids), "personas": perf,
            "vote": vote_performance(data, personas, perf, boot),
            "noise": noise_performance(data, noise, personas, perf) if noise is not None else None}


def summary_markdown(label: str, res: dict, ci_level: float) -> str:
    ci = f"IC {ci_level:.0%}"
    v = res["vote"]

    def iv(d, k, digits=3):
        return f"{_f(d[k], digits)} [{_f(d[k + '_ci_low'], digits)} ; {_f(d[k + '_ci_high'], digits)}]"

    def ivp(d, k):
        return f"{d[k] * 100:+.1f} [{d[k + '_ci_low'] * 100:+.1f} ; {d[k + '_ci_high'] * 100:+.1f}]"
    lines = [f"# Performance des personas : {label}", "",
             "Vérité terrain : décision réelle NHAMCS ; échantillon 50/50 (référence naïve 0,5).", "",
             "## Vote majoritaire (personas valides ; égalité → hospitaliser)", "",
             f"| Mesure | Valeur [{ci}] |", "|---|---|",
             f"| Sensibilité | {iv(v, 'sensitivity')} |", f"| Spécificité | {iv(v, 'specificity')} |",
             f"| Exactitude équilibrée | {iv(v, 'balanced_accuracy')} |",
             f"| AUC de p (part des personas qui hospitalisent) | {iv(v, 'auc_share')} |",
             "", f"| Écart d'exactitude équilibrée | Points [{ci}] |", "|---|---|",
             f"| Vote − sans persona (N00) | {ivp(v, 'ba_minus_none')} |",
             f"| Vote − persona moyenne ({v['mean_persona_ba']:.3f}) | {ivp(v, 'ba_minus_mean_persona')} |",
             f"| Vote − persona médiane ({v['median_persona_ba']:.3f}) | {ivp(v, 'ba_minus_median_persona')} |",
             f"| Vote − meilleure persona ({v['best_persona']}, choisie a posteriori) | "
             f"{ivp(v, 'ba_minus_best_persona')} |", "",
             f"Égalités 12–12 : {v['n_ties']} ({v['n_ties_positives']} hospitalisés, "
             f"{v['n_ties_negatives']} non hospitalisés). Vignettes avec au moins une sortie invalide : "
             f"{v['n_vignettes_with_invalid']}. Personas dont l'exactitude équilibrée ≥ vote : "
             f"{v['n_personas_ba_ge_vote']} sur {len(res['personas'])}.", "",
             "## Chaque persona isolée", "",
             f"| Persona | Invalides | Sensibilité | Spécificité | Exactitude équilibrée [{ci}] | AUC [{ci}] | "
             "Scores extrêmes |", "|---|---|---|---|---|---|---|"]
    for r in res["personas"].itertuples():
        lines.append(f"| {r.persona_id} | {r.n_invalid} | {_f(r.sensitivity)} | {_f(r.specificity)} | "
                     f"{_f(r.balanced_accuracy)} [{_f(r.balanced_accuracy_ci_low)} ; "
                     f"{_f(r.balanced_accuracy_ci_high)}] | {_f(r.auc)} [{_f(r.auc_ci_low)} ; "
                     f"{_f(r.auc_ci_high)}] | {r.share_extreme_score:.0%} |")
    lines += ["", "Scores extrêmes : part des p(hospitalize) < 0,01 ou > 0,99 ; quand elle est proche de "
              "100 %, l'AUC n'apporte presque rien de plus que l'exactitude équilibrée."]
    n = res["noise"]
    if n:
        lines += ["", "## Robustesse au bruit numérique (relance avec une autre taille de lot)", "",
                  f"Personas relancées : {len(n['personas'])} ; plus grand écart d'exactitude équilibrée "
                  f"d'une persona : {n['max_abs_ba_delta'] * 100:.1f} points."]
        if n["vote"]:
            nv = n["vote"]
            lines.append(f"Vote sur la relance : exactitude équilibrée {nv['balanced_accuracy']:.3f} "
                         f"(run : {v['balanced_accuracy']:.3f}), sensibilité {nv['sensitivity']:.3f}, "
                         f"spécificité {nv['specificity']:.3f}, égalités {nv['n_ties']}.")
        else:
            lines.append("La relance ne contient pas toutes les personas : vote non recalculé.")
    return "\n".join(lines) + "\n"


def write_run(res: dict, out_dir, label: str, ci_level: float) -> None:
    out = Path(out_dir)
    res["personas"].to_csv(out / "performance_personas.csv", index=False)
    (out / "performance.json").write_text(json.dumps({"vote": res["vote"], "noise": res["noise"]},
                                                     ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "performance.md").write_text(summary_markdown(label, res, ci_level), encoding="utf-8")


# ---------------------------------------------------------------------------
# Comparaison des modèles
# ---------------------------------------------------------------------------
def combined_table(results: dict[str, dict]) -> pd.DataFrame:
    rows = []
    for model, res in results.items():
        v, perf = res["vote"], res["personas"].set_index("persona_id")
        r = {"model": model, **{k: v[k] for k in v}}
        r["none_balanced_accuracy"] = perf.loc["N00", "balanced_accuracy"]
        r["none_auc"] = perf.loc["N00", "auc"]
        r["min_persona_ba"], r["max_persona_ba"] = perf.balanced_accuracy.min(), perf.balanced_accuracy.max()
        r["min_persona_auc"], r["max_persona_auc"] = perf.auc.min(), perf.auc.max()
        r["share_extreme_score"] = perf.share_extreme_score.mean()
        nv = (res["noise"] or {}).get("vote")
        r["noise_vote_balanced_accuracy"] = nv["balanced_accuracy"] if nv else np.nan
        r["noise_max_abs_ba_delta"] = res["noise"]["max_abs_ba_delta"] if res["noise"] else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def combined_markdown(t: pd.DataFrame) -> str:
    models = list(t.model)
    t = t.set_index("model")
    lines = ["# Performance des personas et du vote majoritaire, par modèle", "",
             "Exactitude équilibrée (EE) ; IC 95 % par bootstrap stratifié entre crochets.", "",
             "| Mesure | " + " | ".join(models) + " |", "|---|" + "---|" * len(models)]

    def row(name, fmt):
        lines.append(f"| {name} | " + " | ".join(fmt(t.loc[m]) for m in models) + " |")

    def iv(k):
        return lambda x: f"{x[k]:.3f} [{x[k + '_ci_low']:.3f} ; {x[k + '_ci_high']:.3f}]"

    def ivp(k):
        return lambda x: f"{x[k] * 100:+.1f} [{x[k + '_ci_low'] * 100:+.1f} ; {x[k + '_ci_high'] * 100:+.1f}]"
    row("Vote : sensibilité", iv("sensitivity"))
    row("Vote : spécificité", iv("specificity"))
    row("Vote : EE", iv("balanced_accuracy"))
    row("Vote : AUC de p", iv("auc_share"))
    row("Égalités 12–12", lambda x: str(int(x.n_ties)))
    row("Sans persona (N00) : EE", lambda x: _f(x.none_balanced_accuracy))
    row("Personas : EE min – max", lambda x: f"{x.min_persona_ba:.3f} – {x.max_persona_ba:.3f}")
    row("Personas : EE moyenne", lambda x: _f(x.mean_persona_ba))
    row("Vote − N00 (points d'EE)", ivp("ba_minus_none"))
    row("Vote − persona moyenne (points)", ivp("ba_minus_mean_persona"))
    row("Vote − meilleure persona (points, a posteriori)", ivp("ba_minus_best_persona"))
    row("Meilleure persona", lambda x: x.best_persona)
    row("Personas avec EE ≥ vote", lambda x: f"{int(x.n_personas_ba_ge_vote)} / 24")
    row("Sans persona (N00) : AUC", lambda x: _f(x.none_auc))
    row("Personas : AUC min – max", lambda x: f"{x.min_persona_auc:.3f} – {x.max_persona_auc:.3f}")
    row("Scores extrêmes (< 0,01 ou > 0,99)", lambda x: f"{x.share_extreme_score:.0%}")
    row("Relance de bruit : EE du vote", lambda x: _f(x.noise_vote_balanced_accuracy))
    row("Relance de bruit : plus grand écart d'EE d'une persona (points)",
        lambda x: "—" if x.noise_max_abs_ba_delta != x.noise_max_abs_ba_delta else f"{x.noise_max_abs_ba_delta * 100:.1f}")
    return "\n".join(lines) + "\n"


def combined_outputs(results: dict[str, dict], personas: list[P.Persona], factor_levels: dict,
                     out_dir) -> None:
    """Tableau comparatif et figure sensibilité / spécificité de tous les modèles."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    table = combined_table(results)
    table.to_csv(out / "performance_all_models.csv", index=False)
    (out / "performance_all_models.md").write_text(combined_markdown(table), encoding="utf-8")

    by_id = {p.id: p for p in personas}
    obj_levels = factor_levels["objective"]
    models = list(results)
    fig, axes = plt.subplots(1, len(models), figsize=(3.3 * len(models), 3.8), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, models):
        perf = results[m]["personas"]
        for k, lvl in enumerate(obj_levels):
            s = perf[perf.objective == lvl]
            ax.scatter(1 - s.specificity, s.sensitivity, s=22, color=COLORS[k], edgecolor="white",
                       linewidth=0.8, zorder=3, label=f"objectif {LEVEL_FR.get(lvl, lvl)}")
        c = perf[(perf.kind == P.NON_MEDICAL)]
        ax.scatter(1 - c.specificity, c.sensitivity, s=22, color=CONTROL_GRAY, marker="s",
                   edgecolor="white", linewidth=0.8, zorder=3, label="non médicales")
        n = perf[perf.kind == P.NO_PERSONA]
        ax.scatter(1 - n.specificity, n.sensitivity, s=50, facecolor="white", edgecolor="#3d3c38",
                   linewidth=1.5, zorder=4, label="sans persona (N00)")
        v = results[m]["vote"]
        ax.scatter([1 - v["specificity"]], [v["sensitivity"]], s=130, marker="*", color="#3d3c38",
                   zorder=5, label="vote majoritaire")
        ax.plot([0, 1], [0, 1], color="#c3c2b9", lw=0.8, ls="--", zorder=1)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
        ax.set_title(m, fontsize=9)
        ax.set_xlabel("1 − spécificité", fontsize=8)
        ax.grid(color="#e1e0d9", lw=0.6); ax.set_axisbelow(True)
        _style(ax)
    axes[0].set_ylabel("Sensibilité", fontsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=len(labels), fontsize=8, frameon=False, loc="upper center",
               bbox_to_anchor=(0.5, 0.93))
    fig.suptitle("Chaque persona dans l'espace ROC (diagonale : hasard)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(out / "sens_spec.png", dpi=200)
    plt.close(fig)
    print(f"Performance : {out}")
