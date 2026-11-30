"""Tests de src/performance.py sur des décisions synthétiques."""
from pathlib import Path

import numpy as np
import pytest

from src import analysis as A
from src import performance as Perf
from src import personas as P
from src import variability as V

ROOT = Path(__file__).resolve().parents[1]
CFG = A.load_config(ROOT / "config" / "experiment.yaml")
SPEC = P.load_yaml(ROOT / CFG["personas"]["file"])
PERSONAS = P.build_personas(SPEC, CFG["seed"])
IDS = [p.id for p in PERSONAS]


def random_run(n=40, seed=0) -> A.RunData:
    rng = np.random.default_rng(seed)
    y = (rng.random((n, len(IDS))) < 0.5).astype(float)
    labels = np.array([1] * (n // 2) + [0] * (n - n // 2))
    return A.RunData([f"c{i}" for i in range(n)], IDS, y, labels)


def test_rates():
    y = np.array([[1, 0], [1, 1], [0, np.nan], [1, 0]], dtype=float)
    labels = np.array([1, 1, 0, 0])
    sens, spec, ba = Perf.rates(y, labels)
    assert sens.tolist() == [1.0, 0.5]
    assert spec.tolist() == [0.5, 1.0]          # NaN exclu pour la 2e colonne
    assert ba.tolist() == [0.75, 0.75]


def test_auc():
    labels = np.array([1, 1, 0, 0])
    assert Perf.auc(np.array([0.9, 0.8, 0.2, 0.1]), labels) == pytest.approx(1.0)
    assert Perf.auc(np.array([0.1, 0.2, 0.8, 0.9]), labels) == pytest.approx(0.0)
    assert Perf.auc(np.array([0.5, 0.5, 0.5, 0.5]), labels) == pytest.approx(0.5)
    # 1 paire inversée sur 4 : AUC 0,75 ; NaN ignoré
    assert Perf.auc(np.array([0.9, 0.3, 0.4, 0.1, np.nan]), np.array([1, 1, 0, 0, 1])) == pytest.approx(0.75)


def test_majority_vote_ties_and_invalid():
    y = np.array([[1, 1, 0, 0], [1, 0, 0, 0], [1, 1, 0, np.nan], [0, np.nan, np.nan, np.nan]], dtype=float)
    vote, p, tie = Perf.majority_vote(y)
    assert vote.tolist() == [1, 0, 1, 0]        # égalité → hospitaliser ; vote sur les valides
    assert tie.tolist() == [True, False, False, False]
    assert p.tolist() == pytest.approx([0.5, 0.25, 2 / 3, 0.0])
    with pytest.raises(ValueError):
        Perf.majority_vote(np.array([[np.nan, np.nan]]))


def test_persona_and_vote_performance():
    data = random_run()
    scores = np.where(np.isnan(data.y), np.nan, data.y * 0.8 + 0.1)
    boot = V.Boot.make(data.labels, 30, 0.95, seed=0)
    perf = Perf.persona_performance(data, scores, PERSONAS, boot).set_index("persona_id")
    sens, spec, ba = Perf.rates(data.y, data.labels)
    assert perf.balanced_accuracy.to_numpy() == pytest.approx(ba)
    # score = fonction croissante de la décision : AUC = exactitude équilibrée
    assert perf.auc.to_numpy() == pytest.approx(ba)
    assert (perf.share_extreme_score == 0).all()
    v = Perf.vote_performance(data, PERSONAS, perf.reset_index(), boot)
    vote, _, tie = Perf.majority_vote(data.y)
    _, _, vba = Perf.rates(vote, data.labels)
    assert v["balanced_accuracy"] == pytest.approx(vba[0])
    assert v["n_ties"] == int(tie.sum())
    assert v["ba_minus_none"] == pytest.approx(vba[0] - perf.loc["N00", "balanced_accuracy"])
    assert v["ba_minus_mean_persona"] == pytest.approx(vba[0] - ba.mean())
    assert v["balanced_accuracy_ci_low"] <= v["balanced_accuracy"] <= v["balanced_accuracy_ci_high"]


def test_noise_performance():
    data = random_run()
    boot = V.Boot.make(data.labels, 10, 0.95, seed=0)
    scores = np.full(data.y.shape, np.nan)
    perf = Perf.persona_performance(data, scores, PERSONAS, boot)
    same = A.RunData(data.case_ids, data.persona_ids, data.y.copy(), data.labels)
    out = Perf.noise_performance(data, same, PERSONAS, perf)
    assert out["max_abs_ba_delta"] == pytest.approx(0.0)
    assert out["vote"] is not None
    partial = A.RunData(data.case_ids, ["N00"], data.y[:, [IDS.index("N00")]], data.labels)
    out = Perf.noise_performance(data, partial, PERSONAS, perf)
    assert out["personas"] == ["N00"] and out["vote"] is None
