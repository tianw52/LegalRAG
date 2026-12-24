"""Court and jurisdiction of dataset rows (canlegal_courts.yaml) and the update script."""

from __future__ import annotations

import pytest

from legalrag.ingestion.canlegal_loader import (
    CanLegalRAGBenchLoader,
    _court_config,
    court_code,
    document_year,
    resolve_court,
)
from legalrag.ingestion.case_cards import build_card, court_level
from scripts.update_courts import changed, update_demo

SCC_URL = "https://www.canlii.org/en/ca/scc/doc/1997/1997canlii342/1997canlii342.html"


def test_the_datasets_own_code_wins():
    assert court_code("ONCA", "1999 CANLII 3686", SCC_URL) == "ONCA"


def test_court_from_the_canlii_address():
    assert resolve_court("UNKNOWN", "1997 CANLII 342", "R. v. Feeney", SCC_URL) == ("Supreme Court of Canada", "federal")
    assert court_code("UNKNOWN", "x", "https://www.canlii.org/fr/on/onhrt/doc/2008/x.html") == "HRTO"
    assert court_code("STATUTE", "RSC 1985, c C-46", "https://www.canlii.org/en/ca/laws/stat/x.html") is None
    assert court_code("UNKNOWN", "x", "https://canlii.ca/t/1fr4h") is None


def test_reviewed_court_beats_the_citation_rules():
    assert resolve_court("UNKNOWN", "1956 CARSWELLONT 77") == ("Supreme Court of Canada", "federal")
    assert resolve_court("UNKNOWN", "1956 CARSWELLONT 78") == (None, "ON")


@pytest.mark.parametrize(("citation", "jurisdiction"), [
    ("RSC, 1985, c C-8", "federal"),
    ("The Constitution Act, 1982, Schedule B to the Canada Act 1982 (UK)", "federal"),
    ("OREG/114", "ON"),
    ("RRO 1990, Reg 194", "ON"),
    ("The King's Bench Rules, Sask Gaz December 27, 2013, 2684", "SK"),
    ("no such law", "unknown"),
])
def test_statute_jurisdictions(citation, jurisdiction):
    assert resolve_court("STATUTE", citation) == (None, jurisdiction)


def test_every_code_has_a_court_and_a_level():
    cfg = _court_config()
    assert {*cfg["reviewed"].values(), *cfg["databases"].values()} <= set(cfg["courts"])
    assert all(court_level(code, "", "") != "unknown" for code in cfg["courts"])


def test_loader_and_card_use_the_resolved_court():
    doc = CanLegalRAGBenchLoader._to_document({"citation": "1997 CANLII 342", "name": "R. v. Feeney", "original_source": "UNKNOWN",
                                               "year": 1997, "url": SCC_URL, "text": "Lamer C.J."})
    assert (doc.metadata.court_abbrev, doc.metadata.jurisdiction) == ("SCC", "federal")
    assert build_card(doc, "UNKNOWN")["court_level"] == "apex"


@pytest.mark.parametrize(("citation", "url", "year"), [
    ("1997 CANLII 342", None, 2012),
    ("RSC 1985, c C-46", None, 2012),
    ("45 DLR (4th) 741", "https://www.canlii.org/en/bc/bcca/doc/1987/1987canlii2509/1987canlii2509.html", 1987),
    ("ALTAREG/198", "https://www.canlii.org/en/ab/laws/regu/alta-reg-198-2004/latest/alta-reg-198-2004.html", 2004),
    ("OREG/114", "https://canlii.ca/t/56lkl", 1999),
    ("CQLR c B-1, r 3.1", "https://canlii.ca/t/557k4", None),
])
def test_year_is_not_the_datasets_placeholder(citation, url, year):
    assert document_year(citation, 2012, url) == year


WANTED = {"d1": {"court": "Supreme Court of Canada", "court_abbrev": "SCC", "jurisdiction": "federal", "year": 1997,
                 "citation": "1997 CANLII 342", "court_level": "apex"}}


def test_changed_lists_only_differences():
    old = {"court": None, "court_abbrev": None, "jurisdiction": "unknown", "year": 2012}
    new = {k: WANTED["d1"][k] for k in old}
    assert changed({"d1": old, "d2": old}, WANTED) == {"d1": new}
    assert changed({"d1": new}, WANTED) == {}


def test_update_demo():
    doc = {"doc_id": "d1", "court": None, "court_abbrev": None, "jurisdiction": "unknown", "card": {"court_level": "unknown"}}
    demo = {"events": [{"documents": [doc]}], "trace": [{"citation": "1997 CANLII 342", "jurisdiction": "unknown"}],
            "other": {"doc_id": "d9", "citation": "1997 CANLII 342", "jurisdiction": "ON"}}
    assert update_demo(demo, WANTED) == 5
    assert (doc["court_abbrev"], doc["card"]["court_level"], demo["trace"][0]["jurisdiction"]) == ("SCC", "apex", "federal")
    assert demo["other"]["jurisdiction"] == "ON"
    assert update_demo(demo, WANTED) == 0


class FakeOpenSearch:
    """Two pages of one passage each, then nothing."""

    def __init__(self, vector):
        self.pages = [[{"_id": f"c{i}", "sort": [f"c{i}"], "_source": {
            "doc_id": "d1", "text": f"t{i}", "is_parent": False, "embedding": vector, "jurisdiction": "unknown"}}] for i in range(2)]

    def search(self, index, body):
        return {"hits": {"hits": self.pages.pop(0) if self.pages else []}}


def _client(monkeypatch, vector):
    from legalrag.opensearch import client as mod

    written = []
    monkeypatch.setattr(mod.helpers, "bulk", lambda _c, actions, **_: (len(written.extend(actions) or written), []))
    c = object.__new__(mod.OpenSearchClient)
    c._client, c.index_name = FakeOpenSearch(vector), "idx"
    return c, written


def test_update_document_fields_keeps_text_and_vectors(monkeypatch):
    c, written = _client(monkeypatch, [0.1, 0.2])
    assert c.update_document_fields("d1", {"jurisdiction": "federal"}) == 2
    assert [w["_id"] for w in written] == ["c0", "c1"]
    assert written[1]["_source"] == {"doc_id": "d1", "text": "t1", "is_parent": False, "embedding": [0.1, 0.2], "jurisdiction": "federal"}


def test_update_document_fields_writes_nothing_without_vectors(monkeypatch):
    c, written = _client(monkeypatch, None)
    with pytest.raises(RuntimeError, match="without a vector"):
        c.update_document_fields("d1", {"jurisdiction": "federal"})
    assert written == []
