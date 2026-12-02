"""Tests de la démo (demo/export.py, demo/app.py) sur des runs synthétiques."""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from src import analysis as A
from src import personas as P

ROOT = Path(__file__).resolve().parents[1]
CFG = A.load_config(ROOT / "config" / "experiment.yaml")
DEMO_CFG = A.load_config(ROOT / "config" / "demo.yaml")
SPEC = P.load_yaml(ROOT / CFG["personas"]["file"])
PERSONAS = P.build_personas(SPEC, CFG["seed"])
IDS = [p.id for p in PERSONAS]
MARKERS = [CFG["parsing"]["thinking_start"], CFG["parsing"]["thinking_end"]]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def fake_experiment(tmp: Path, n: int = 30, seed: int = 0) -> dict:
    """Vignettes + deux runs (un avec raisonnement) ; renvoie une config d'expérience."""
    rng = np.random.default_rng(seed)
    vignettes = [{"case_id": f"ed2022_{i}", "label": int(i % 2 == 0),
                  "vignette": f"Patient {i}: 54-year-old with chest pain."} for i in range(n)]
    write_jsonl(tmp / "vignettes.jsonl", vignettes)
    runs = []
    for k, (label, thinking) in enumerate((("Model T", True), ("Model D", False))):
        d = tmp / f"run{k}"
        d.mkdir()
        fp = {"persona_ids": IDS, "model": {"id": f"org/model-{k}", "revision": "abc"},
              "generation": {"mode": "thinking" if thinking else None},
              "thinking_markers": MARKERS if thinking else [None, None]}
        (d / "run_config.json").write_text(json.dumps({"fingerprint": fp}), encoding="utf-8")
        raw, parsed = [], []
        by_id = {p.id: p for p in PERSONAS}
        for v in vignettes:
            p_case = rng.random()
            for pid in IDS:
                dec = int(rng.random() < p_case)
                word = "hospitalize" if dec else "do_not_hospitalize"
                answer = json.dumps({"decision": word})
                out = f"{MARKERS[0]}thought\nreasoning {pid}{MARKERS[1]}{answer}" if thinking else answer
                raw.append({"case_id": v["case_id"], "persona_id": pid,
                            "prompt": P.build_prompt(by_id[pid], v["vignette"], SPEC), "output": out})
                parsed.append({"case_id": v["case_id"], "persona_id": pid, "decision": dec,
                               "parse_status": "ok_strict", "p_hospitalize": float(dec)})
        # une sortie invalide, pour vérifier qu'elle est comptée
        parsed[1].update(decision=None, parse_status="invalid_json", p_hospitalize=None)
        write_jsonl(d / "raw.jsonl", raw)
        write_jsonl(d / "parsed.jsonl", parsed)
        runs.append({"label": label, "dir": str(d)})
    return {**CFG, "inference": {**CFG["inference"], "vignettes": str(tmp / "vignettes.jsonl")},
            "personas": {**CFG["personas"], "file": str(ROOT / CFG["personas"]["file"])},
            "analysis": {**CFG["analysis"], "runs": runs}}


SMALL_CFG = {**DEMO_CFG, "selection": {"n_divisive_per_class": 3, "n_random_per_class": 2}}


@pytest.fixture
def demo_data(tmp_path):
    from demo import export
    exp = fake_experiment(tmp_path)
    return json.loads(json.dumps(export.build_demo_data(SMALL_CFG, exp)))   # comme après lecture du fichier


def test_select_cases_per_class():
    from demo import export
    ids = [f"c{i}" for i in range(20)]
    labels = np.array([1, 0] * 10)
    dis = np.linspace(0, 0.5, 20)
    sel = export.select_cases(ids, labels, dis, n_divisive=2, n_random=3, seed=1)
    reasons = dict(sel)
    assert len(sel) == 10
    assert [c for c, _ in sel] == sorted(reasons, key=ids.index)          # ordre du fichier
    assert {c for c, r in sel if r == "divisive"} == {"c19", "c18", "c17", "c16"}
    for cls in (0, 1):
        assert sum(labels[ids.index(c)] == cls for c in reasons) == 5
    assert sel == export.select_cases(ids, labels, dis, 2, 3, seed=1)       # reproductible
    with pytest.raises(ValueError):
        export.select_cases(ids, labels, dis, 6, 5, seed=1)


def test_export_content(demo_data):
    assert len(demo_data["cases"]) == 10
    assert [p["id"] for p in demo_data["personas"]] == IDS
    case = demo_data["cases"][0]
    assert set(case["outputs"]) == {"Model T", "Model D"}
    assert set(case["outputs"]["Model T"]) == set(IDS)
    out_t = case["outputs"]["Model T"][IDS[0]]
    assert out_t["thinking"].startswith("thought") and "{" not in out_t["thinking"]
    assert json.loads(out_t["answer"])["decision"] in ("hospitalize", "do_not_hospitalize")
    assert case["outputs"]["Model D"][IDS[0]]["thinking"] is None
    s = demo_data["models"][0]["summary"]
    assert s["n_calls"] == 30 * 24 and s["n_invalid"] == 1 and s["n_vignettes"] == 30
    assert sum(r["n_invalid"] for r in s["personas"].values()) == 1


def test_export_rejects_prompt_mismatch(tmp_path):
    from demo import export
    exp = fake_experiment(tmp_path)
    raw_path = Path(exp["analysis"]["runs"][0]["dir"]) / "raw.jsonl"
    rows = [json.loads(line) for line in raw_path.read_text().splitlines()]
    for r in rows:
        r["prompt"] += " (edited)"
    write_jsonl(raw_path, rows)
    with pytest.raises(ValueError, match="prompt"):
        export.build_demo_data(SMALL_CFG, exp)


def test_app_prompt_matches_src(demo_data):
    from demo import app
    case = demo_data["cases"][0]
    for p in PERSONAS:
        entry = app.personas_by_id(demo_data)[p.id]
        assert app.build_prompt(demo_data, entry, case["vignette"]) == P.build_prompt(p, case["vignette"], SPEC)


def test_vote_rule():
    from demo import app

    def outs(decisions):
        return {str(i): {"decision": d} for i, d in enumerate(decisions)}

    tie = app.vote(outs([1] * 12 + [0] * 12))
    assert tie["decision"] == 1 and tie["tie"] and tie["disagreement"] == 0.5
    v = app.vote(outs([1] * 5 + [0] * 18 + [None]))
    assert v["decision"] == 0 and v["n_valid"] == 23 and v["n_invalid"] == 1
    assert v["disagreement"] == pytest.approx(5 / 23)
    assert math.isnan(app.vote(outs([None]))["disagreement"])


def test_app_renders(demo_data):
    from demo import app
    case = demo_data["cases"][0]
    grid = app.grid_html(demo_data, case, "Model T")
    assert grid.count("<td") == 24
    assert "Real decision" in app.summary_html(demo_data, case, "Model T")
    assert len(app.models_table(demo_data, case)) == 2
    head, prompt, thinking, answer = app.persona_detail(demo_data, case, "Model D", "N00")
    assert "N00" in head and "without a reasoning block" in thinking
    assert len(app.results_table(demo_data)) == 2
    rates = app.persona_rates(demo_data, "Model T")
    assert len(set(rates.Persona)) == 24 and set(rates.Group) == {
        *DEMO_CFG["labels"]["objective"].values(), "Controls"}
    assert len(app.case_choices(demo_data, "divisive")) == 6
    app.build_app(demo_data)   # l'interface se construit sans erreur
