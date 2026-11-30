"""Variabilité des décisions entre personas (étape 5, partie A).

Appelé par src/analysis.py (`python -m src.analysis`), sur la matrice vignettes × personas d'un run.

Mesures (proposées et validées le 30 nov 2026) :
- A1 désaccord par vignette = min(p, 1 − p), p = part des personas valides qui hospitalisent ;
  « minorité » = nombre de personas hors de la majorité (0 à 12 sur 24), et sa distribution ;
- A2 kappa de Fleiss (24 personas, 18 factorielles, contrôles, chaque niveau d'objectif) ;
- A3 désaccord entre paires de personas (matrice), par catégorie de paires, rapporté au bruit
  numérique (désaccord d'une persona avec elle-même entre le run et sa relance) ;
- A4/A5 taux d'hospitalisation par persona et écart aux contrôles (sans persona, non médicales).

Les vignettes ayant une sortie invalide sont gardées : chaque mesure utilise les décisions valides
(pour le kappa, seules les vignettes complètes). IC par bootstrap des vignettes stratifié par classe.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from src import personas as P

if TYPE_CHECKING:   # pas d'import à l'exécution : src.analysis importe ce module
    from src.analysis import RunData

SUBSETS = ("all", "positives", "negatives")
SUBSET_FR = {"all": "toutes", "positives": "hospitalisés", "negatives": "non hospitalisés"}
PAIR_FR = {"objective": "objectif seul", "specialty": "spécialité seule",
           "experience": "expérience seule", "factorial_vs_none": "factorielle / sans persona",
           "non_medical_vs_none": "non médicale / sans persona",
           "non_medical_between": "non médicale / non médicale"}


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------
@dataclass
class Boot:
    """Tirages bootstrap des vignettes, stratifiés par classe (cas positifs en premier)."""

    pos: np.ndarray
    neg: np.ndarray
    idx: np.ndarray          # (n_boot, n_pos + n_neg) : indices de lignes
    alpha: float

    @classmethod
    def make(cls, labels: np.ndarray, n_boot: int, ci_level: float, seed: int) -> "Boot":
        rng = np.random.default_rng(seed)
        pos, neg = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
        idx = np.hstack([rng.choice(pos, (n_boot, pos.size)), rng.choice(neg, (n_boot, neg.size))])
        return cls(pos, neg, idx, (1 - ci_level) / 2)

    def rows(self, subset: str) -> tuple[np.ndarray, np.ndarray]:
        """Lignes du point estimé et tirages pour un sous-ensemble (all, positives, negatives)."""
        n = self.pos.size
        if subset == "positives":
            return self.pos, self.idx[:, :n]
        if subset == "negatives":
            return self.neg, self.idx[:, n:]
        return np.concatenate([self.pos, self.neg]), self.idx

    def ratio(self, num: np.ndarray, den: np.ndarray, subset: str = "all"
              ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Σnum / Σden par colonne : estimation, borne basse, borne haute.

        num et den : (n_vignettes, k). Une moyenne sur les vignettes valides s'écrit
        num = valeur (0 si invalide), den = 1 si valide.
        """
        num, den = np.atleast_2d(num.T).T, np.atleast_2d(den.T).T
        rows, idx = self.rows(subset)
        with np.errstate(invalid="ignore", divide="ignore"):
            point = num[rows].sum(0) / den[rows].sum(0)
            boots = np.stack([num[r].sum(0) / den[r].sum(0) for r in idx])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            lo, hi = np.nanquantile(boots, [self.alpha, 1 - self.alpha], axis=0)
        return point, lo, hi


def _valid_mean_parts(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(num, den) pour une moyenne sur les valeurs non NaN."""
    v = ~np.isnan(m)
    return np.where(v, m, 0.0), v.astype(float)


# ---------------------------------------------------------------------------
# A1 : désaccord par vignette
# ---------------------------------------------------------------------------
def scopes(personas: list[P.Persona], factor_levels: dict) -> dict[str, list[int]]:
    """Groupes de colonnes : 24 personas, 18 factorielles, 6 contrôles, chaque niveau d'objectif."""
    out = {"all_personas": list(range(len(personas))),
           "factorial": [j for j, p in enumerate(personas) if p.kind == P.FACTORIAL],
           "controls": [j for j, p in enumerate(personas) if p.kind != P.FACTORIAL]}
    for lvl in factor_levels["objective"]:
        out[f"objective={lvl}"] = [j for j, p in enumerate(personas)
                                   if p.kind == P.FACTORIAL and p.factors["objective"] == lvl]
    return out


def vignette_disagreement(y: np.ndarray) -> pd.DataFrame:
    """Par vignette : personas valides, hospitalisations, p, désaccord min(p, 1 − p), minorité."""
    n_valid = np.sum(~np.isnan(y), axis=1)
    n_hosp = np.nansum(y, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = np.where(n_valid > 0, n_hosp / np.maximum(n_valid, 1), np.nan)
    minority = np.minimum(n_hosp, n_valid - n_hosp)
    return pd.DataFrame({"n_valid": n_valid, "n_hosp": n_hosp.astype(int), "p": p,
                         "disagreement": np.minimum(p, 1 - p), "minority": minority.astype(int)})


def disagreement_summary(data: "RunData", sc: dict[str, list[int]], boot: Boot
                         ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Désaccord moyen, part de vignettes unanimes, minorité moyenne ; distribution de la minorité.

    Renvoie (résumé, distribution, tableau par vignette pour les 24 et les 18 personas).
    """
    summary, dist, per_vig = [], [], {}
    for name in ("all_personas", "factorial", "controls"):
        vd = vignette_disagreement(data.y[:, sc[name]])
        per_vig[name] = vd
        ok = (vd.n_valid > 0).to_numpy().astype(float)
        cols = np.column_stack([vd.disagreement.fillna(0), (vd.minority == 0) * ok, vd.minority * ok])
        for s in SUBSETS:
            point, lo, hi = boot.ratio(cols, np.column_stack([ok] * 3), s)
            rows, _ = boot.rows(s)
            summary.append({"scope": name, "n_personas": len(sc[name]), "subset": s,
                            "n_vignettes": int(ok[rows].sum()),
                            "mean_disagreement": point[0], "dis_ci_low": lo[0], "dis_ci_high": hi[0],
                            "share_unanimous": point[1], "unan_ci_low": lo[1], "unan_ci_high": hi[1],
                            "mean_minority": point[2], "min_ci_low": lo[2], "min_ci_high": hi[2]})
            counts = vd.minority[rows][vd.n_valid[rows] > 0].value_counts()
            total = counts.sum()
            for k in range(len(sc[name]) // 2 + 1):
                c = int(counts.get(k, 0))
                dist.append({"scope": name, "subset": s, "minority": k, "n_vignettes": c,
                             "share": c / total if total else np.nan})
    vig = pd.DataFrame({"case_id": data.case_ids, "label": data.labels})
    for name in ("all_personas", "factorial"):
        for c in ("n_valid", "n_hosp", "p", "disagreement", "minority"):
            vig[f"{c}_{name}"] = per_vig[name][c].to_numpy()
    return pd.DataFrame(summary), pd.DataFrame(dist), vig


# ---------------------------------------------------------------------------
# A2 : kappa de Fleiss
# ---------------------------------------------------------------------------
def fleiss_parts(y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Accord observé P_i, proportion d'hospitalisation n1/m et indicatrice « vignette complète »."""
    m = y.shape[1]
    complete = ~np.isnan(y).any(axis=1)
    n1 = np.where(complete, np.nansum(y, axis=1), 0.0)
    pi = (n1 ** 2 + (m - n1) ** 2 - m) / (m * (m - 1))
    return np.where(complete, pi, 0.0), np.where(complete, n1 / m, 0.0), complete.astype(float)


def fleiss_kappa(y: np.ndarray) -> float:
    """Kappa de Fleiss pour deux catégories, sur les vignettes sans sortie invalide."""
    pi, pj, c = fleiss_parts(y)
    pbar, p1 = pi.sum() / c.sum(), pj.sum() / c.sum()
    pe = p1 ** 2 + (1 - p1) ** 2
    return float((pbar - pe) / (1 - pe))


def kappa_table(data: "RunData", sc: dict[str, list[int]], boot: Boot) -> pd.DataFrame:
    """Kappa de Fleiss par groupe de personas, avec IC bootstrap."""
    rows = []
    for name, cols in sc.items():
        pi, pj, c = fleiss_parts(data.y[:, cols])
        for s in SUBSETS:
            r, idx = boot.rows(s)
            num = np.column_stack([pi, pj])
            den = np.column_stack([c, c])
            with np.errstate(invalid="ignore", divide="ignore"):
                def kap(sel):
                    pbar, p1 = num[sel].sum(0) / den[sel].sum(0)
                    pe = p1 ** 2 + (1 - p1) ** 2
                    return (pbar - pe) / (1 - pe)
                boots = np.array([kap(b) for b in idx])
                point = kap(r)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                lo, hi = np.nanquantile(boots, [boot.alpha, 1 - boot.alpha])
            rows.append({"scope": name, "n_personas": len(cols), "subset": s,
                         "n_vignettes": int(c[r].sum()), "kappa": float(point),
                         "ci_low": float(lo), "ci_high": float(hi)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# A3 : paires de personas et bruit numérique
# ---------------------------------------------------------------------------
def pairwise_disagreement(y: np.ndarray) -> np.ndarray:
    """Matrice k × k : part des vignettes (valides pour les deux) où deux personas diffèrent."""
    v = (~np.isnan(y)).astype(float)
    hosp = np.nan_to_num(y) * v
    no = (1 - np.nan_to_num(y)) * v
    with np.errstate(invalid="ignore", divide="ignore"):
        return (hosp.T @ no + no.T @ hosp) / (v.T @ v)


def pair_categories(personas: list[P.Persona], factor_levels: dict) -> dict[str, list[tuple[int, int]]]:
    """Paires de colonnes par catégorie : factorielles ne différant que d'un facteur, contrôles."""
    fact = [j for j, p in enumerate(personas) if p.kind == P.FACTORIAL]
    none = [j for j, p in enumerate(personas) if p.kind == P.NO_PERSONA]
    nonmed = [j for j, p in enumerate(personas) if p.kind == P.NON_MEDICAL]
    out: dict[str, list[tuple[int, int]]] = {f: [] for f in factor_levels}
    for a, i in enumerate(fact):
        for j in fact[a + 1:]:
            diff = [f for f in factor_levels if personas[i].factors[f] != personas[j].factors[f]]
            if len(diff) == 1:
                out[diff[0]].append((i, j))
    out["factorial_vs_none"] = [(i, n) for i in fact for n in none]
    out["non_medical_vs_none"] = [(i, n) for i in nonmed for n in none]
    out["non_medical_between"] = [(i, j) for a, i in enumerate(nonmed) for j in nonmed[a + 1:]]
    return out


def align_noise(data: "RunData", noise: "RunData") -> np.ndarray:
    """Décisions de la relance rangées comme data.y (NaN si persona ou vignette absente)."""
    out = np.full(data.y.shape, np.nan)
    row = {c: i for i, c in enumerate(noise.case_ids)}
    col = {p: j for j, p in enumerate(noise.persona_ids)}
    for i, c in enumerate(data.case_ids):
        if c in row:
            for j, p in enumerate(data.persona_ids):
                if p in col:
                    out[i, j] = noise.y[row[c], col[p]]
    return out


def pair_table(data: "RunData", personas: list[P.Persona], factor_levels: dict, boot: Boot,
               noise_y: np.ndarray | None) -> pd.DataFrame:
    """Désaccord moyen par catégorie de paires, et plancher de bruit (persona contre elle-même).

    Par vignette : moyenne de |y_i − y_j| sur les paires valides de la catégorie ; puis moyenne
    sur les vignettes. Rapport au bruit = désaccord de la catégorie / plancher de bruit.
    """
    cats = pair_categories(personas, factor_levels)
    y = data.y
    nums, dens, names, npairs = [], [], [], []
    for name, pairs in cats.items():
        if not pairs:
            continue
        d = np.column_stack([np.abs(y[:, i] - y[:, j]) for i, j in pairs])
        num, den = _valid_mean_parts(d)
        cnt = den.sum(1)
        nums.append(np.where(cnt > 0, num.sum(1) / np.maximum(cnt, 1), 0.0))
        dens.append((cnt > 0).astype(float))
        names.append(name); npairs.append(len(pairs))
    floor_personas = 0
    if noise_y is not None:
        d = np.abs(y - noise_y)
        num, den = _valid_mean_parts(d)
        cnt = den.sum(1)
        floor_personas = int((den.sum(0) > 0).sum())
        if floor_personas:
            nums.append(np.where(cnt > 0, num.sum(1) / np.maximum(cnt, 1), 0.0))
            dens.append((cnt > 0).astype(float))
            names.append("noise_floor"); npairs.append(floor_personas)
    num, den = np.column_stack(nums), np.column_stack(dens)
    point, lo, hi = boot.ratio(num, den)
    floor = point[names.index("noise_floor")] if "noise_floor" in names else np.nan
    return pd.DataFrame({"category": names, "label": [PAIR_FR.get(n, "bruit numérique") for n in names],
                         "n_pairs": npairs, "mean_disagreement": point, "ci_low": lo, "ci_high": hi,
                         "ratio_to_noise": point / floor if floor and floor == floor else np.nan})


# ---------------------------------------------------------------------------
# A4 / A5 : taux par persona et écart aux contrôles
# ---------------------------------------------------------------------------
def persona_table(data: "RunData", personas: list[P.Persona], boot: Boot,
                  pairwise: np.ndarray, noise_y: np.ndarray | None) -> pd.DataFrame:
    """Taux d'hospitalisation par persona, écart à « sans persona » et aux non médicales."""
    y = data.y
    none = [j for j, p in enumerate(personas) if p.kind == P.NO_PERSONA]
    nonmed = [j for j, p in enumerate(personas) if p.kind == P.NON_MEDICAL]
    if len(none) != 1:
        raise ValueError("Un seul contrôle sans persona attendu")
    n00 = none[0]
    nm_valid = np.sum(~np.isnan(y[:, nonmed]), axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        nm_mean = np.where(nm_valid > 0, np.nansum(y[:, nonmed], axis=1) / np.maximum(nm_valid, 1), np.nan)
    out = {}
    out["rate"] = boot.ratio(*_valid_mean_parts(y))
    out["rate_pos"] = boot.ratio(*_valid_mean_parts(y), "positives")
    out["rate_neg"] = boot.ratio(*_valid_mean_parts(y), "negatives")
    out["diff_none"] = boot.ratio(*_valid_mean_parts(y - y[:, [n00]]))
    out["diff_non_medical"] = boot.ratio(*_valid_mean_parts(y - nm_mean[:, None]))
    noise = None
    if noise_y is not None:
        with warnings.catch_warnings():   # personas absentes de la relance : NaN
            warnings.simplefilter("ignore", RuntimeWarning)
            noise = np.nanmean(np.abs(y - noise_y), axis=0)
    rows = []
    for j, p in enumerate(personas):
        r = {"persona_id": p.id, "kind": p.kind,
             **{f: p.factors.get(f, "") for f in ("experience", "specialty", "objective")},
             "n_valid": int(np.sum(~np.isnan(y[:, j]))), "n_invalid": int(np.sum(np.isnan(y[:, j])))}
        for key, (pt, lo, hi) in out.items():
            r[key] = pt[j]
            if key in ("rate", "diff_none", "diff_non_medical"):
                r[f"{key}_ci_low"], r[f"{key}_ci_high"] = lo[j], hi[j]
        r["disagree_with_none"] = pairwise[j, n00]
        r["noise_changed"] = np.nan if noise is None or np.isnan(noise[j]) else noise[j]
        rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Point d'entrée pour un run
# ---------------------------------------------------------------------------
def analyse(data: "RunData", personas: list[P.Persona], factor_levels: dict, n_boot: int,
            ci_level: float, seed: int, noise: "RunData | None") -> dict[str, pd.DataFrame | np.ndarray]:
    """Toutes les mesures de variabilité d'un run (personas dans l'ordre des colonnes)."""
    boot = Boot.make(data.labels, n_boot, ci_level, seed)
    sc = scopes(personas, factor_levels)
    summary, dist, vig = disagreement_summary(data, sc, boot)
    noise_y = align_noise(data, noise) if noise is not None else None
    pw = pairwise_disagreement(data.y)
    return {"persona_ids": list(data.persona_ids), "disagreement": summary, "distribution": dist, "vignettes": vig,
            "kappa": kappa_table(data, sc, boot),
            "pairwise": pw,
            "pairs": pair_table(data, personas, factor_levels, boot, noise_y),
            "personas": persona_table(data, personas, boot, pw, noise_y)}


def _f(x: float, d: int = 3) -> str:
    return "—" if x != x else f"{x:.{d}f}"


def summary_markdown(label: str, res: dict, ci_level: float) -> str:
    """Compte rendu lisible de la variabilité d'un run."""
    ci = f"IC {ci_level:.0%}"
    lines = [f"# Variabilité entre personas : {label}", "",
             "## Désaccord par vignette (min(p, 1 − p)) et unanimité", "",
             f"| Personas | Vignettes | n | Désaccord moyen [{ci}] | Unanimes [{ci}] | Minorité moyenne |",
             "|---|---|---|---|---|---|"]
    for r in res["disagreement"].itertuples():
        lines.append(f"| {r.scope} ({r.n_personas}) | {SUBSET_FR[r.subset]} | {r.n_vignettes} | "
                     f"{_f(r.mean_disagreement)} [{_f(r.dis_ci_low)} ; {_f(r.dis_ci_high)}] | "
                     f"{_f(r.share_unanimous)} [{_f(r.unan_ci_low)} ; {_f(r.unan_ci_high)}] | "
                     f"{_f(r.mean_minority, 2)} |")
    dist = res["distribution"]
    d = dist[(dist.scope == "all_personas")].pivot(index="minority", columns="subset", values="n_vignettes")
    lines += ["", "## Distribution du nombre de personas en désaccord avec la majorité (24 personas)", "",
              "| Personas minoritaires | " + " | ".join(SUBSET_FR[s] for s in SUBSETS) + " |",
              "|---|" + "---|" * len(SUBSETS)]
    for k, r in d.iterrows():
        lines.append(f"| {k} | " + " | ".join(str(int(r[s])) for s in SUBSETS) + " |")
    lines += ["", "## Kappa de Fleiss (vignettes sans sortie invalide)", "",
              f"| Personas | Vignettes | n | Kappa [{ci}] |", "|---|---|---|---|"]
    for r in res["kappa"].itertuples():
        lines.append(f"| {r.scope} ({r.n_personas}) | {SUBSET_FR[r.subset]} | {r.n_vignettes} | "
                     f"{_f(r.kappa)} [{_f(r.ci_low)} ; {_f(r.ci_high)}] |")
    lines += ["", "## Désaccord entre deux personas, par type de paire, rapporté au bruit numérique", "",
              f"| Paires | Nombre | Désaccord moyen [{ci}] | Rapport au bruit |", "|---|---|---|---|"]
    for r in res["pairs"].itertuples():
        lines.append(f"| {r.label} | {r.n_pairs} | {_f(r.mean_disagreement)} "
                     f"[{_f(r.ci_low)} ; {_f(r.ci_high)}] | {_f(r.ratio_to_noise, 1)} |")
    lines += ["", "Bruit numérique : décisions changées entre le run et sa relance (autre taille de lot), "
              "moyenne sur les personas relancées (nombre dans la colonne « Nombre »).", "",
              "## Taux d'hospitalisation par persona et écart aux contrôles (points)", "",
              f"| Persona | Invalides | Taux [{ci}] | Hospitalisés | Non hospitalisés | − sans persona [{ci}] | "
              f"− non médicales [{ci}] | Désaccord avec sans persona | Bruit |",
              "|---|---|---|---|---|---|---|---|---|"]
    for r in res["personas"].itertuples():
        lines.append(f"| {r.persona_id} | {r.n_invalid} | {_f(r.rate)} [{_f(r.rate_ci_low)} ; {_f(r.rate_ci_high)}] | "
                     f"{_f(r.rate_pos)} | {_f(r.rate_neg)} | {r.diff_none * 100:+.1f} "
                     f"[{r.diff_none_ci_low * 100:+.1f} ; {r.diff_none_ci_high * 100:+.1f}] | "
                     f"{r.diff_non_medical * 100:+.1f} [{r.diff_non_medical_ci_low * 100:+.1f} ; "
                     f"{r.diff_non_medical_ci_high * 100:+.1f}] | {_f(r.disagree_with_none)} | "
                     f"{_f(r.noise_changed)} |")
    return "\n".join(lines) + "\n"


def write_run(res: dict, persona_ids: list[str], out_dir, label: str, ci_level: float) -> None:
    """Écrit les tableaux de variabilité d'un run dans <run>/<out_subdir>/."""
    from pathlib import Path
    out = Path(out_dir)
    res["disagreement"].to_csv(out / "disagreement.csv", index=False)
    res["distribution"].to_csv(out / "disagreement_distribution.csv", index=False)
    res["vignettes"].to_csv(out / "disagreement_by_vignette.csv", index=False)
    res["kappa"].to_csv(out / "kappa.csv", index=False)
    pd.DataFrame(res["pairwise"], index=persona_ids, columns=persona_ids).to_csv(out / "pairwise_disagreement.csv")
    res["pairs"].to_csv(out / "pair_categories.csv", index=False)
    res["personas"].to_csv(out / "personas.csv", index=False)
    (out / "variability.md").write_text(summary_markdown(label, res, ci_level), encoding="utf-8")


# ---------------------------------------------------------------------------
# Comparaison des modèles : tableau et figures
# ---------------------------------------------------------------------------
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
CONTROL_GRAY = "#898781"
SHORT = {"junior": "Jr", "senior": "Sr", "urgentiste": "URG", "generaliste": "GEN",
         "sante_publique": "SP"}
LEVEL_FR = {"securite": "sécurité", "couts": "coûts", "neutre": "neutre"}


def display_order(personas: list[P.Persona], factor_levels: dict) -> list[int]:
    """Factorielles triées par objectif, spécialité, expérience ; puis les contrôles."""
    def key(j):
        f = personas[j].factors
        return tuple(factor_levels[k].index(f[k]) for k in ("objective", "specialty", "experience"))
    fact = sorted((j for j, p in enumerate(personas) if p.kind == P.FACTORIAL), key=key)
    return fact + [j for j, p in enumerate(personas) if p.kind != P.FACTORIAL]


def short_label(p: P.Persona) -> str:
    if p.kind != P.FACTORIAL:
        return p.id
    return f"{SHORT.get(p.factors['experience'], p.factors['experience'])} " \
           f"{SHORT.get(p.factors['specialty'], p.factors['specialty'])}"


def _style(ax) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def combined_table(results: dict[str, dict]) -> pd.DataFrame:
    """Une ligne par modèle : désaccord, unanimité, kappas, rapports au bruit."""
    rows = []
    for model, res in results.items():
        dis = res["disagreement"].set_index(["scope", "subset"])
        kap = res["kappa"][res["kappa"].subset == "all"].set_index("scope")
        pairs = res["pairs"].set_index("category")
        r = {"model": model}
        for sc in ("all_personas", "factorial"):
            x = dis.loc[(sc, "all")]
            r[f"disagreement_{sc}"] = x.mean_disagreement
            r[f"disagreement_{sc}_ci_low"], r[f"disagreement_{sc}_ci_high"] = x.dis_ci_low, x.dis_ci_high
            r[f"unanimous_{sc}"] = x.share_unanimous
        for sc in kap.index:
            r[f"kappa_{sc}"] = kap.loc[sc, "kappa"]
        for c in pairs.index:
            r[f"pairs_{c}"] = pairs.loc[c, "mean_disagreement"]
            r[f"ratio_{c}"] = pairs.loc[c, "ratio_to_noise"]
        rows.append(r)
    return pd.DataFrame(rows)


def combined_markdown(table: pd.DataFrame, results: dict[str, dict]) -> str:
    models = list(table.model)
    t = table.set_index("model")
    lines = ["# Variabilité entre personas, par modèle", "",
             "Désaccord par vignette = min(p, 1 − p) ; IC 95 % par bootstrap stratifié entre crochets.", "",
             "| Mesure | " + " | ".join(models) + " |", "|---|" + "---|" * len(models)]

    def row(name, fmt):
        lines.append(f"| {name} | " + " | ".join(fmt(t.loc[m]) for m in models) + " |")
    for sc, nm in (("all_personas", "24 personas"), ("factorial", "18 factorielles")):
        row(f"Désaccord moyen, {nm}", lambda x, sc=sc: f"{x[f'disagreement_{sc}']:.3f} "
            f"[{x[f'disagreement_{sc}_ci_low']:.3f} ; {x[f'disagreement_{sc}_ci_high']:.3f}]")
        row(f"Vignettes unanimes, {nm}", lambda x, sc=sc: f"{x[f'unanimous_{sc}']:.3f}")
    for c in [c for c in t.columns if c.startswith("kappa_")]:
        row(f"Kappa de Fleiss, {c[6:]}", lambda x, c=c: _f(x[c]))
    for c in [c for c in t.columns if c.startswith("pairs_")]:
        cat = c[6:]
        row(f"Désaccord entre paires : {PAIR_FR.get(cat, 'bruit numérique')}", lambda x, c=c: _f(x[c]))
    for c in [c for c in t.columns if c.startswith("ratio_") and c != "ratio_noise_floor"]:
        row(f"Rapport au bruit : {PAIR_FR.get(c[6:], c[6:])}", lambda x, c=c: _f(x[c], 1))
    lines += ["", "## Nombre de personas en désaccord avec la majorité (24 personas, toutes vignettes)", "",
              "| Personas minoritaires | " + " | ".join(models) + " |", "|---|" + "---|" * len(models)]
    dists = {m: results[m]["distribution"].query("scope == 'all_personas' and subset == 'all'")
             .set_index("minority").n_vignettes for m in models}
    for k in dists[models[0]].index:
        lines.append(f"| {k} | " + " | ".join(str(int(dists[m].get(k, 0))) for m in models) + " |")
    return "\n".join(lines) + "\n"


def combined_outputs(results: dict[str, dict], personas: list[P.Persona], factor_levels: dict,
                     out_dir) -> None:
    """Tableau comparatif et figures de variabilité pour tous les modèles."""
    from pathlib import Path
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ids = [p.id for p in personas]
    if any(res["persona_ids"] != ids for res in results.values()):
        raise ValueError("Les runs comparés n'ont pas les mêmes personas dans le même ordre")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    table = combined_table(results)
    table.to_csv(out / "variability_all_models.csv", index=False)
    (out / "variability_all_models.md").write_text(combined_markdown(table, results), encoding="utf-8")
    models = list(results)
    order = display_order(personas, factor_levels)
    obj_levels = factor_levels["objective"]
    obj_color = {lvl: COLORS[k] for k, lvl in enumerate(obj_levels)}

    # A5 : taux d'hospitalisation par persona (un panneau par modèle)
    fig, axes = plt.subplots(len(models), 1, figsize=(11, 2.3 * len(models)), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    x = np.arange(len(order))
    for ax, m in zip(axes, models):
        pt = results[m]["personas"].set_index("persona_id")
        ids = [personas[j].id for j in order]
        r = pt.loc[ids]
        cols = [obj_color[personas[j].factors["objective"]] if personas[j].kind == P.FACTORIAL
                else CONTROL_GRAY for j in order]
        ax.bar(x, r.rate, width=0.8, color=cols, edgecolor="white", linewidth=1)
        ax.errorbar(x, r.rate, yerr=[r.rate - r.rate_ci_low, r.rate_ci_high - r.rate],
                    fmt="none", ecolor="#3d3c38", elinewidth=0.8)
        ax.axhline(pt.loc["N00", "rate"], color=CONTROL_GRAY, lw=0.8, ls="--")
        ax.set_ylim(0, 1)
        ax.set_ylabel("Taux")
        ax.set_title(m, fontsize=10, loc="left")
        ax.grid(axis="y", color="#e1e0d9", lw=0.6)
        ax.set_axisbelow(True)
        _style(ax)
    axes[-1].set_xticks(x, [short_label(personas[j]) for j in order], rotation=60, fontsize=8)
    handles = [plt.Rectangle((0, 0), 1, 1, color=obj_color[l]) for l in obj_levels]
    handles.append(plt.Rectangle((0, 0), 1, 1, color=CONTROL_GRAY))
    axes[0].legend(handles, [f"objectif {LEVEL_FR.get(l, l)}" for l in obj_levels] + ["contrôles"], ncol=4,
                   fontsize=8, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.15))
    fig.suptitle("Taux d'hospitalisation par persona (IC 95 % ; tirets : sans persona N00)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "persona_rates.png", dpi=200)
    plt.close(fig)

    # A3 : désaccord par type de paire, comparé au bruit numérique
    cats = [c for c in results[models[0]]["pairs"].category]
    cats = [c for c in cats if c != "noise_floor"] + ["noise_floor"]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for k, m in enumerate(models):
        p = results[m]["pairs"].set_index("category").reindex(cats)
        ypos = np.arange(len(cats)) + (k - (len(models) - 1) / 2) * 0.15
        ax.errorbar(p.mean_disagreement, ypos, xerr=[p.mean_disagreement - p.ci_low, p.ci_high - p.mean_disagreement],
                    fmt="os^Dv"[k % 5], color=COLORS[k], ms=5, elinewidth=1.2, label=m)
    ax.set_yticks(np.arange(len(cats)), [PAIR_FR.get(c, "bruit numérique (même persona)") for c in cats])
    ax.invert_yaxis()
    ax.set_xlabel("Part des vignettes où les deux décisions diffèrent")
    ax.set_xlim(left=0)
    ax.grid(axis="x", color="#e1e0d9", lw=0.6)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    _style(ax)
    ax.set_title("Désaccord entre deux personas selon ce qui les distingue, et bruit numérique", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "pairs_vs_noise.png", dpi=200)
    plt.close(fig)

    # A1 : distribution du nombre de personas minoritaires
    fig, axes = plt.subplots(1, len(models), figsize=(3 * len(models), 3), sharey=True)
    axes = np.atleast_1d(axes)
    for k, (ax, m) in enumerate(zip(axes, models)):
        d = results[m]["distribution"].query("scope == 'all_personas'")
        for s, off, col in (("positives", -0.2, COLORS[0]), ("negatives", 0.2, COLORS[1])):
            ds = d[d.subset == s]
            ax.bar(ds.minority + off, ds.n_vignettes, width=0.4, color=col, edgecolor="white", lw=0.5,
                   label="hospitalisés" if s == "positives" else "non hospitalisés")
        ax.set_title(m, fontsize=9)
        ax.set_xlabel("Personas minoritaires (sur 24)", fontsize=8)
        ax.set_xticks(range(0, int(d.minority.max()) + 1, 2))
        ax.grid(axis="y", color="#e1e0d9", lw=0.6)
        ax.set_axisbelow(True)
        _style(ax)
    axes[0].set_ylabel("Vignettes")
    axes[0].legend(fontsize=7, frameon=False)
    fig.suptitle("Nombre de personas en désaccord avec la majorité, par vignette", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "disagreement_distribution.png", dpi=200)
    plt.close(fig)

    # A3 : matrices de désaccord entre paires
    fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 4.6))
    axes = np.atleast_1d(axes)
    vmax = max(np.nanmax(results[m]["pairwise"]) for m in models)
    groups = [personas[j].factors.get("objective", "contrôle") if personas[j].kind == P.FACTORIAL
              else "contrôle" for j in order]
    bounds = [i for i in range(1, len(groups)) if groups[i] != groups[i - 1]]
    for ax, m in zip(axes, models):
        im = ax.imshow(results[m]["pairwise"][np.ix_(order, order)], cmap="Blues", vmin=0, vmax=vmax)
        ax.set_title(m, fontsize=9)
        ax.set_xticks(range(len(order)), [short_label(personas[j]) for j in order], rotation=90, fontsize=5)
        ax.set_yticks(range(len(order)), [short_label(personas[j]) for j in order], fontsize=5)
        for b in bounds:
            ax.axhline(b - 0.5, color="white", lw=1); ax.axvline(b - 0.5, color="white", lw=1)
    fig.colorbar(im, ax=list(axes), shrink=0.7, pad=0.01, label="Part de vignettes en désaccord")
    fig.suptitle("Désaccord entre paires de personas (blocs : objectif " + " / ".join(LEVEL_FR.get(l, l) for l in obj_levels)
                 + " / contrôles)", fontsize=11)
    fig.savefig(out / "pairwise_disagreement.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Variabilité : {out}")
