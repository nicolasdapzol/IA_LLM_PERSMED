"""Tests de src/variability.py sur des décisions synthétiques."""
from pathlib import Path

import numpy as np
import pytest

from src import analysis as A
from src import personas as P
from src import variability as V

ROOT = Path(__file__).resolve().parents[1]
CFG = A.load_config(ROOT / "config" / "experiment.yaml")
SPEC = P.load_yaml(ROOT / CFG["personas"]["file"])
PERSONAS = P.build_personas(SPEC, CFG["seed"])
IDS = [p.id for p in PERSONAS]
FACTORS = SPEC["factors"]


def random_run(n=40, seed=0) -> A.RunData:
    rng = np.random.default_rng(seed)
    y = (rng.random((n, len(IDS))) < 0.5).astype(float)
    labels = np.array([1] * (n // 2) + [0] * (n - n // 2))
    return A.RunData([f"c{i}" for i in range(n)], IDS, y, labels)


def boot(data, n_boot=50):
    return V.Boot.make(data.labels, n_boot, 0.95, seed=0)


def test_vignette_disagreement_and_minority():
    y = np.array([[1, 1, 1, 1], [1, 0, 1, 1], [1, 0, 0, 1], [1, np.nan, 0, 0]], dtype=float)
    vd = V.vignette_disagreement(y)
    assert list(vd.minority) == [0, 1, 2, 1]
    assert vd.disagreement.tolist() == pytest.approx([0, 0.25, 0.5, 1 / 3])
    assert list(vd.n_valid) == [4, 4, 4, 3]


def test_disagreement_summary_and_distribution():
    data = random_run()
    sc = V.scopes(PERSONAS, FACTORS)
    assert len(sc["all_personas"]) == 24 and len(sc["factorial"]) == 18
    assert len(sc["controls"]) == 6 and len(sc["objective=securite"]) == 6
    summ, dist, vig = V.disagreement_summary(data, sc, boot(data))
    r = summ.set_index(["scope", "subset"]).loc[("all_personas", "all")]
    vd = V.vignette_disagreement(data.y)
    assert r.mean_disagreement == pytest.approx(vd.disagreement.mean())
    assert r.share_unanimous == pytest.approx((vd.minority == 0).mean())
    assert r.dis_ci_low <= r.mean_disagreement <= r.dis_ci_high
    d = dist[(dist.scope == "all_personas") & (dist.subset == "all")]
    assert d.minority.tolist() == list(range(13))
    assert d.n_vignettes.sum() == len(data.case_ids)
    pos = dist[(dist.scope == "all_personas") & (dist.subset == "positives")].n_vignettes.sum()
    assert pos == 20
    assert len(vig) == len(data.case_ids)


def test_fleiss_kappa_known_values():
    perfect = np.array([[1, 1, 1], [0, 0, 0], [1, 1, 1], [0, 0, 0]], dtype=float)
    assert V.fleiss_kappa(perfect) == pytest.approx(1.0)
    # Exemple calculé à la main : P_i = 1, 1/3, 1/3, 1 ; p1 = 0,5 ; Pe = 0,5 ; kappa = 1/3
    y = np.array([[1, 1, 1], [1, 1, 0], [0, 0, 1], [0, 0, 0]], dtype=float)
    assert V.fleiss_kappa(y) == pytest.approx(1 / 3)
    with_nan = np.vstack([y, [[1, np.nan, 0]]])          # vignette incomplète ignorée
    assert V.fleiss_kappa(with_nan) == pytest.approx(1 / 3)


def test_kappa_table_matches_function():
    data = random_run()
    sc = V.scopes(PERSONAS, FACTORS)
    kt = V.kappa_table(data, sc, boot(data)).set_index(["scope", "subset"])
    assert kt.loc[("factorial", "all"), "kappa"] == pytest.approx(V.fleiss_kappa(data.y[:, sc["factorial"]]))


def test_pairwise_disagreement():
    y = np.array([[1, 0, 1], [1, 1, np.nan], [0, 0, 1]], dtype=float)
    m = V.pairwise_disagreement(y)
    assert m[0, 1] == pytest.approx(1 / 3)
    assert m[0, 2] == pytest.approx(1 / 2)        # vignette 2 ignorée (NaN)
    assert m[1, 2] == pytest.approx(1.0)
    assert np.allclose(np.diag(m), 0) and np.allclose(m, m.T)


def test_pair_categories_counts():
    cats = V.pair_categories(PERSONAS, FACTORS)
    assert len(cats["objective"]) == 18 and len(cats["specialty"]) == 18
    assert len(cats["experience"]) == 9 and len(cats["factorial_vs_none"]) == 18
    assert len(cats["non_medical_vs_none"]) == 5 and len(cats["non_medical_between"]) == 10
    for i, j in cats["objective"]:
        fi, fj = PERSONAS[i].factors, PERSONAS[j].factors
        assert fi["objective"] != fj["objective"]
        assert fi["specialty"] == fj["specialty"] and fi["experience"] == fj["experience"]


def test_pair_table_and_noise_floor():
    data = random_run()
    noise = A.RunData(data.case_ids, ["N00"], data.y[:, [IDS.index("N00")]].copy(), data.labels)
    noise.y[:4, 0] = 1 - noise.y[:4, 0]                 # 4 décisions changées sur 40
    ny = V.align_noise(data, noise)
    assert np.isnan(ny[:, 0]).all() and not np.isnan(ny[:, IDS.index("N00")]).any()
    pt = V.pair_table(data, PERSONAS, FACTORS, boot(data), ny).set_index("category")
    assert pt.loc["noise_floor", "mean_disagreement"] == pytest.approx(0.1)
    assert pt.loc["noise_floor", "n_pairs"] == 1
    obj = V.pair_categories(PERSONAS, FACTORS)["objective"]
    expected = np.mean([np.mean([abs(data.y[v, i] - data.y[v, j]) for i, j in obj])
                        for v in range(len(data.case_ids))])
    assert pt.loc["objective", "mean_disagreement"] == pytest.approx(expected)
    assert pt.loc["objective", "ratio_to_noise"] == pytest.approx(expected / 0.1)


def test_persona_table_rates_and_differences():
    data = random_run()
    data.y[0, 0] = np.nan
    pw = V.pairwise_disagreement(data.y)
    t = V.persona_table(data, PERSONAS, boot(data), pw, None).set_index("persona_id")
    pid, n00 = IDS[0], IDS.index("N00")
    assert t.loc[pid, "n_invalid"] == 1
    assert t.loc[pid, "rate"] == pytest.approx(np.nanmean(data.y[:, 0]))
    expected = np.nanmean(data.y[1:, 0] - data.y[1:, n00])
    assert t.loc[pid, "diff_none"] == pytest.approx(expected)
    assert t.loc["N00", "diff_none"] == pytest.approx(0.0)
    assert np.isnan(t.loc[pid, "noise_changed"])
