"""The weight of a source, against the table shared with the web app."""

import json
from pathlib import Path

import pytest

from legalrag.explore.authority import weight, weight_text
from legalrag.explore.schemas import Evidence

CASES = json.loads((Path(__file__).parents[1] / "fixtures" / "authority_cases.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["why"])
def test_weight(case):
    doc = case["doc"]
    assert weight(doc_type=doc.get("doc_type"), level=doc.get("court_level", "unknown"), code=doc.get("court_abbrev"),
                  jurisdiction=doc.get("jurisdiction"), province=case["province"]) == case["weight"]


def _source(**kw) -> Evidence:
    return Evidence(evidence_id="e1", text="…", **kw)


def test_weight_text_names_the_place():
    onca = _source(citation="2020 ONCA 1", court_abbrev="ONCA", jurisdiction="ON", doc_type="case")
    assert weight_text(onca, "ON") == "lower courts in ON must follow it"
    assert weight_text(onca, "BC") == "not binding, can persuade"
    scc = _source(citation="[1986] 1 SCR 103", court_abbrev="UNKNOWN", case_name="R. v. Oakes, [1986] 1 S.C.R. 103",
                  jurisdiction="federal", doc_type="case")
    assert weight_text(scc, "BC") == "every court in Canada must follow it"
    law = _source(citation="RSBC 1996, c 113", jurisdiction="BC", doc_type="statute")
    assert weight_text(law, "ON") == "law of BC, does not apply in ON"


def test_federal_court_of_appeal_binds_only_federal_courts():
    fca = _source(citation="2015 FCA 1", court_abbrev="FCA", jurisdiction="federal", doc_type="case")
    assert weight_text(fca, "BC") == "federal courts and tribunals must follow it, provincial courts do not have to"


def test_sources_carry_their_court_level():
    from legalrag.core.models import Chunk, LegalDocumentMetadata, RetrievedChunk
    from legalrag.explore.engine import ExplorationEngine

    engine = ExplorationEngine.__new__(ExplorationEngine)
    engine._question_id = "q"

    def level(**meta):
        m = LegalDocumentMetadata(source_path="x", **meta)
        chunk = Chunk(chunk_id="c", doc_id="d", text="t", char_start=0, char_end=1, metadata=m)
        return engine._evidence("?", [RetrievedChunk(chunk=chunk, score=1.0)])[1].court_level

    assert level(citation="2020 BCCA 1", court_abbrev="BCCA", doc_type="case") == "appeal"
    assert level(citation="RSBC 1996, c 113", doc_type="statute") is None


def test_the_chat_reads_the_weight_in_each_header():
    from legalrag.explore.chat_tools import passages_text

    onca = _source(citation="2020 ONCA 1", court="Court of Appeal for Ontario", court_abbrev="ONCA", jurisdiction="ON",
                   year=2020, doc_type="case")
    head = passages_text([onca], 100, "BC").splitlines()[0]
    assert head == "[e1] 2020 ONCA 1 · Court of Appeal for Ontario · ON · 2020 · not binding, can persuade"


def test_document_counts_are_read_once_and_optional():
    from legalrag.explore.engine import ExplorationEngine

    class Client:
        calls = 0

        def count_by(self, index, field):
            self.calls += 1
            if self.calls == 1:
                raise ConnectionError("no index yet")
            return {"BC": 191, "federal": 442}

    engine = ExplorationEngine.__new__(ExplorationEngine)
    engine.os_client, engine._cases_cfg, engine._document_counts = Client(), {"cards_index": "cards"}, None
    assert engine.document_counts() is None
    assert engine.document_counts() == engine.document_counts() == {"BC": 191, "federal": 442}
    assert engine.os_client.calls == 2
