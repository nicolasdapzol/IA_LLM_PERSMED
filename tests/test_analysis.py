"""Tests de src/analysis.py sur des décisions synthétiques."""
from pathlib import Path

import numpy as np
import pytest

from src import analysis as A
from src import personas as P

ROOT = Path(__file__).resolve().parents[1]
CFG = A.load_config(ROOT / "config" / "experiment.yaml")
SPEC = P.load_yaml(ROOT / CFG["personas"]["file"])
PERSONAS = P.build_personas(SPEC, CFG["seed"])
ACFG = CFG["analysis"]
IDS = [p.id for p in PERSONAS]
BY_ID = {p.id: p for p in PERSONAS}


def contrasts():
    return A.build_contrasts(PERSONAS, SPEC["factors"], ACFG["reference_levels"],
                             ACFG["medical_identity_objective"])


def random_run(n=40, seed=0) -> A.RunData:
    rng = np.random.default_rng(seed)
    y = (rng.random((n, len(IDS))) < 0.5).astype(float)
    labels = np.array([1] * (n // 2) + [0] * (n - n // 2))
    return A.RunData([f"c{i}" for i in range(n)], IDS, y, labels)


def direct_rate(data, ids, rows):
    cols = [data.persona_ids.index(p) for p in ids]
    return data.y[np.ix_(rows, cols)].mean()


def test_contrast_groups():
    cs = {c.name: c for c in contrasts()}
    assert len(cs["objective:securite-neutre"].a) == 6
    assert len(cs["specialty:urgentiste-generaliste"].b) == 6
    assert len(cs["experience:senior-junior"].a) == 9
    assert cs["identity:medical-none"].b == ("N00",)
    assert len(cs["identity:non_medical-none"].a) == 5
    assert all(BY_ID[p].factors["objective"] == "neutre" for p in cs["identity:medical-none"].a)


def test_effects_match_direct_rates():
    data = random_run()
    cs = contrasts()
    eff = A.estimate_effects(data, cs, n_boot=50, ci_level=0.95, seed=1)
    pos, neg = np.flatnonzero(data.labels == 1), np.flatnonzero(data.labels == 0)
    allr = np.arange(len(data.case_ids))
    for c in cs:
        r = eff[(eff.contrast == c.name)].set_index("outcome")
        for o, rows in (("all", allr), ("positives", pos), ("negatives", neg)):
            expected = direct_rate(data, c.a, rows) - direct_rate(data, c.b, rows)
            assert r.loc[o, "effect"] == pytest.approx(expected)
        d_sens = direct_rate(data, c.a, pos) - direct_rate(data, c.b, pos)
        d_fpr = direct_rate(data, c.a, neg) - direct_rate(data, c.b, neg)
        assert r.loc["balanced_accuracy", "effect"] == pytest.approx((d_sens - d_fpr) / 2)
        assert (r.ci_low <= r.effect + 1e-12).all() and (r.effect <= r.ci_high + 1e-12).all()


def test_missing_group_drops_vignette():
    data = random_run()
    data.y[0, IDS.index("N00")] = np.nan
    eff = A.estimate_effects(data, contrasts(), n_boot=10, ci_level=0.9, seed=0)
    r = eff[(eff.contrast == "identity:non_medical-none") & (eff.outcome == "all")].iloc[0]
    assert r.n_vignettes == len(data.case_ids) - 1


def test_regression_equals_contrasts_on_balanced_data():
    data = random_run(n=60, seed=3)
    reg, test = A.regression(PERSONAS, data, SPEC["factors"], ACFG["reference_levels"], 0.95)
    eff = A.estimate_effects(data, contrasts(), n_boot=10, ci_level=0.95, seed=0)
    for name, term in (("objective:securite-neutre", "objective:securite"),
                       ("specialty:sante_publique-generaliste", "specialty:sante_publique"),
                       ("experience:senior-junior", "experience:senior")):
        e = eff[(eff.contrast == name) & (eff.outcome == "all")].effect.iloc[0]
        assert reg.set_index("term").loc[term, "coef"] == pytest.approx(e)
    assert test["df"] == 2 * 1 + 1 * 2 + 2 * 2   # obj×spec 4, obj×exp 2, spec×exp 2 = 8
    assert 0 <= test["p_value"] <= 1


def test_variance_decomposition():
    n = 30
    y = np.zeros((n, len(IDS)))
    for j, pid in enumerate(IDS):       # décision entièrement fixée par l'objectif
        y[:, j] = 1.0 if BY_ID[pid].factors.get("objective") == "securite" else 0.0
    data = A.RunData([f"c{i}" for i in range(n)], IDS, y, np.array([1, 0] * (n // 2)))
    var = A.variance_decomposition(PERSONAS, data, SPEC["factors"])
    fac = var[var.scope == "factorial"].set_index("source")
    assert fac.eta2.sum() == pytest.approx(1.0)
    assert fac.loc["objective", "eta2"] == pytest.approx(1.0)
    assert fac.loc["vignette", "eta2"] == pytest.approx(0.0)
    assert var[var.scope == "all_personas"].eta2.sum() == pytest.approx(1.0)


def test_noise_summary():
    data = random_run()
    noise = A.RunData(data.case_ids, data.persona_ids, data.y.copy(), data.labels)
    noise.y[0, 0] = 1 - noise.y[0, 0]
    out = A.noise_summary(data, noise, contrasts())
    assert out["n_changed"] == 1 and out["n_compared"] == data.y.size
    assert "objective:securite-neutre" in out["effects_on_noise_run"]["all"]
    partial = A.RunData(data.case_ids, ["N00"], data.y[:, [IDS.index("N00")]], data.labels)
    assert A.noise_summary(data, partial, contrasts())["effects_on_noise_run"] == {}
