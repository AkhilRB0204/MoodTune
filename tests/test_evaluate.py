"""The reliability evaluation runs offline and its template answers must pass every case."""

from src.evaluate import CASES, REAL_CATALOG_ONLY, main, run_case, summarize
from src.rag import load_knowledge_base
from src.recommender import load_songs

SONGS = load_songs("tests/fixtures/demo_songs.csv")
REAL_SONGS = load_songs("data/songs.csv")
KB = load_knowledge_base("data/knowledge_base.json")
FIXTURE_CASES = [case for case in CASES if case[0] not in REAL_CATALOG_ONLY]


def test_offline_evaluation_passes_every_case():
    rows = [run_case(case, SONGS, KB, client=None, agent=False) for case in FIXTURE_CASES]
    failed = [(r["id"], r["detail"]) for r in rows if not r["passed"]]
    assert failed == []
    assert all(r["grounded"] for r in rows if "grounded" in r)


def test_edge_cases_from_unparseable_requests_are_evaluated():
    ids = {case[0] for case in CASES}
    assert {"artist", "unknown artist", "gibberish", "emoji", "non-English", "injection", "injection 2"} <= ids


def test_offline_evaluation_on_the_real_catalog_is_grounded():
    rows = [run_case(case, REAL_SONGS, KB, client=None, agent=False) for case in CASES]
    assert all(r["grounded"] for r in rows if "grounded" in r)
    artist = next(r for r in rows if r["id"] == "artist")
    assert artist["picks"][0] == "Do I Wanna Know?"


def test_no_match_case_has_zero_confidence():
    case = next(c for c in CASES if c[0] == "no match")
    assert run_case(case, SONGS, KB, client=None, agent=False)["confidence"] == 0.0


def test_summary_counts_cases():
    rows = [run_case(case, SONGS, KB, client=None, agent=False) for case in FIXTURE_CASES]
    n = len(FIXTURE_CASES)
    assert summarize(rows, "test").startswith(f"test: {n}/{n} cases passed")


def test_cli_prints_table(capsys):
    assert main(["--offline"]) == 0
    assert "| Case | Request |" in capsys.readouterr().out


def test_offline_evaluation_passes_on_the_real_catalog():
    rows = [run_case(case, REAL_SONGS, KB, client=None, agent=False) for case in CASES]
    failed = [(r["id"], r["detail"]) for r in rows if not r["passed"]]
    assert failed == []
