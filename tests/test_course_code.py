"""Checks that the exercises work offline. Run: pytest tests"""

import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code" / "python"))
from phd_tools import Agent, MockBackend, genetics, meaning, retrieval, species  # noqa: E402

QUESTIONS = list(csv.DictReader(open(ROOT / "data" / "docs" / "questions.csv", encoding="utf-8")))
needs_r = pytest.mark.skipif(shutil.which("Rscript") is None, reason="R is not installed")


def test_expected_sources_exist():
    sources = {p.source for p in retrieval.INDEX.passages}
    assert len(sources) == 48
    assert {q["expected_source"] for q in QUESTIONS if q["expected_source"]} <= sources


def test_direct_questions_find_the_right_passage_first():
    for q in QUESTIONS:
        if q["type"] == "direct":
            assert retrieval.INDEX.search(q["question"], 1)[0][0].source == q["expected_source"], q["id"]


def test_off_topic_question_finds_nothing():
    assert "message" in retrieval.search_documents(query="How did biochar change soil pH?")[0]


def test_citation_report_flags_invented_source():
    agent = Agent(retrieval.TOOLS, verbose=False, backend=MockBackend(
        [("search_documents", {"query": "oilseed radish nitrogen"})], final=lambda m: "Radish [AGR-01:2] and rye [XYZ-99:1]"))
    agent.run("test")
    assert retrieval.citation_report(agent)["never_retrieved"] == ["XYZ-99:1"]


def test_species_synonym_and_planted_pattern():
    assert species.match_species(name="Triton cristatus")["accepted_name"] == "Triturus cristatus"
    assert species.match_species(name="Bombus terestris")["found"] is False
    years = species.records_per_year(accepted_name="Triturus cristatus")["years"]
    assert years[-1]["records"] > years[0]["records"]
    assert years[-1]["per_1000_records"] < years[0]["per_1000_records"]


def test_species_live_mode_reads_gbif_answers(monkeypatch):
    """The network is replaced by answers in the format of the GBIF API."""
    def fake(path, **params):
        if path == "species/match":
            return {"matchType": "EXACT", "species": "Bombus terrestris", "status": "ACCEPTED", "speciesKey": 1, "classKey": 2, "class": "Insecta"}
        count = {1: 5, 2: 1000}[params["taxonKey"]]
        return {"facets": [{"field": "YEAR", "counts": [{"name": "2020", "count": count}]}]}

    monkeypatch.setenv("SPECIES_SOURCE", "gbif")
    monkeypatch.setattr(species, "_gbif", fake)
    result = species.records_per_year(accepted_name="Bombus terrestris", first_year=2020, last_year=2020)
    assert result["years"][0]["per_1000_records"] == 5.0


@pytest.mark.parametrize("script", ["08_ask_documents", "09_species_agent", "10_evaluate"])
def test_python_scripts_run(script):
    subprocess.run([sys.executable, f"code/python/{script}.py", "--backend", "mock"], cwd=ROOT, check=True, capture_output=True)


@pytest.mark.parametrize("script", ["07_variant_scores", "08_compare_search"])
def test_python_genetics_scripts_run(script):
    subprocess.run([sys.executable, f"code/python/{script}.py"], cwd=ROOT, check=True, capture_output=True)


def test_auc_is_rank_based():
    assert genetics.auc([1.0, 2.0, 3.0, 4.0], [True, True, False, False]) == 1.0
    assert genetics.auc([1.0, 2.0, 3.0, 4.0], [False, False, True, True]) == 0.0
    assert genetics.auc([1.0, 1.0, 1.0, 1.0], [True, False, True, False]) == 0.5


def test_conservation_beats_the_small_dna_model():
    """The numbers quoted in the teacher notes of session 7."""
    sequences, variants = genetics.read_fasta(), genetics.read_variants()
    focal = sequences["species_00"]
    model = genetics.DNALanguageModel(order=4).train(
        [s for name, s in sequences.items() if name != "species_00"])
    labels = [v["effect"] == "deleterious" for v in variants]
    model_auc = genetics.auc([model.score_variant(focal, int(v["position"]), v["alternative_base"])
                              for v in variants], labels)
    baseline_auc = genetics.auc([-genetics.conservation(sequences, "species_00", int(v["position"]))
                                 for v in variants], labels)
    assert round(model_auc, 3) == 0.648
    assert round(baseline_auc, 3) == 0.785


def test_training_on_the_scored_sequence_destroys_the_ranking():
    """Exercise 7.3: memorising the focal sequence makes the scores useless."""
    sequences, variants = genetics.read_fasta(), genetics.read_variants()
    focal = sequences["species_00"]
    five = [s for name, s in sequences.items() if name != "species_00"][:5]
    labels = [v["effect"] == "deleterious" for v in variants]
    scores = {}
    for name, training in (("honest", five), ("leaky", five + [focal])):
        model = genetics.DNALanguageModel(order=8).train(training)
        scores[name] = genetics.auc([model.score_variant(focal, int(v["position"]), v["alternative_base"])
                                     for v in variants], labels)
    assert scores["honest"] - scores["leaky"] > 0.05


def test_meaning_search_finds_the_paraphrases_words_miss():
    index = meaning.MeaningIndex()
    for q in QUESTIONS:
        if q["type"] == "paraphrase":
            found = [p.source for p, s in index.search(q["question"], 3) if s >= meaning.MIN_SCORE]
            assert q["expected_source"] in found, q["id"]
            assert q["expected_source"] not in [
                p.source for p, s in retrieval.INDEX.search(q["question"], 3) if s >= retrieval.MIN_SCORE]


def test_meaning_search_cannot_reject_an_unanswerable_question():
    """The trade-off taught in exercise 8.5: it scores an off-topic question high."""
    index = meaning.MeaningIndex()
    best = index.search("What was the milk yield of the dairy cows?", 1)[0][1]
    assert best > 0.5


def test_app(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest

    import phd_tools
    monkeypatch.setattr(phd_tools, "OUTPUT_DIR", tmp_path)
    app = AppTest.from_file(str(ROOT / "code" / "python" / "13_app.py"), default_timeout=30).run()
    app.text_input[0].input("How many fungicide sprays did fields that followed the forecast receive?")
    app.button[0].click().run()
    assert not app.exception
    assert any("5.4" in m.value and "PAT-01:2" in m.value for m in app.markdown)
    next(b for b in app.button if b.label == "No, wrong").click().run()
    assert "wrong" in (tmp_path / "app_feedback.csv").read_text(encoding="utf-8")


@needs_r
def test_r_gives_the_same_scores():
    code = """source("code/R/agent_core.R"); source("code/R/retrieval.R")
    q <- read.csv("data/docs/questions.csv")$question
    cat(toJSON(lapply(q, function(x) { h <- search_index(INDEX, x); list(source = h$source, score = round(h$score, 6)) }), digits = 6))"""
    out = subprocess.run(["Rscript", "-e", code], cwd=ROOT, check=True, capture_output=True, text=True).stdout
    for q, r in zip(QUESTIONS, json.loads(out), strict=True):
        hits = retrieval.INDEX.search(q["question"], 3)
        assert [p.source for p, _ in hits] == r["source"], q["id"]
        assert [s for _, s in hits] == pytest.approx(r["score"], abs=2e-6)


@needs_r
@pytest.mark.parametrize("script", ["08_ask_documents", "09_species_agent", "10_evaluate"])
def test_r_scripts_run(script):
    subprocess.run(["Rscript", f"code/R/{script}.R", "--backend", "mock"], cwd=ROOT, check=True, capture_output=True)


@needs_r
@pytest.mark.parametrize("script", ["07_variant_scores", "08_compare_search"])
def test_r_genetics_scripts_run(script):
    subprocess.run(["Rscript", f"code/R/{script}.R"], cwd=ROOT, check=True, capture_output=True)


@needs_r
def test_r_gives_the_same_variant_scores():
    code = """source("code/R/agent_core.R"); source("code/R/genetics.R")
    sequences <- read_fasta(); variants <- read_variants(); focal <- sequences[["species_00"]]
    model <- dna_language_model(unlist(sequences[names(sequences) != "species_00"]), 4)
    cat(toJSON(vapply(seq_len(nrow(variants)), function(i)
      score_variant(model, focal, variants$position[i], variants$alternative_base[i]), 0), digits = 8))"""
    out = subprocess.run(["Rscript", "-e", code], cwd=ROOT, check=True, capture_output=True, text=True).stdout
    sequences, variants = genetics.read_fasta(), genetics.read_variants()
    model = genetics.DNALanguageModel(order=4).train(
        [s for name, s in sequences.items() if name != "species_00"])
    mine = [model.score_variant(sequences["species_00"], int(v["position"]), v["alternative_base"])
            for v in variants]
    assert mine == pytest.approx(json.loads(out), abs=1e-8)


@needs_r
def test_r_meaning_search_agrees_with_python():
    code = """source("code/R/agent_core.R"); source("code/R/retrieval.R"); source("code/R/meaning.R")
    m <- build_meaning_index(INDEX, 16)
    q <- read.csv("data/docs/questions.csv")$question
    cat(toJSON(lapply(q, function(x) { h <- search_meaning(m, x); list(source = h$source,
        score = round(h$score, 6)) }), digits = 6))"""
    out = subprocess.run(["Rscript", "-e", code], cwd=ROOT, check=True, capture_output=True, text=True).stdout
    index = meaning.MeaningIndex(16)
    for q, r in zip(QUESTIONS, json.loads(out), strict=True):
        hits = index.search(q["question"], 3)
        assert [p.source for p, _ in hits] == r["source"], q["id"]
        assert [s for _, s in hits] == pytest.approx(r["score"], abs=2e-6)


@needs_r
def test_r_app():
    code = """source("code/R/13_app.R"); LOG <- tempfile()
    testServer(server, { session$setInputs(question = "How many fungicide sprays did fields that followed the forecast receive?", go = 1)
      stopifnot(grepl("5.4", output$result$html), grepl("PAT-01:2", output$result$html))
      session$setInputs(no = 1); stopifnot(grepl("wrong", paste(readLines(LOG), collapse = ""))) })"""
    done = subprocess.run(["Rscript", "-e", code], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
