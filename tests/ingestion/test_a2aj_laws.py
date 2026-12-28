"""Statutes: the A2AJ loader, the Act chunker and the fields they add to the index."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime

import pytest

from legalrag.core.models import LegalDocumentMetadata, RawDocument
from legalrag.ingestion.a2aj_laws_loader import (
    BC_LICENSE,
    A2AJLawsLoader,
    citation_year,
    readable_url,
)
from legalrag.ingestion.act_chunker import ActChunker, embedding_text, part_headings
from legalrag.ingestion.indexer import OpenSearchIndexer
from scripts.build_chunks import law_aliases
from scripts.eval_retrieval import apply_aliases


def _row(dataset="LEGISLATION-FED", citation="SC 2019, c 10", name="Accessible Canada Act", **kw):
    return {
        "dataset": dataset, "citation_en": citation, "citation2_en": None, "name_en": name,
        "document_date_en": datetime(2019, 6, 21, tzinfo=UTC),
        "scraped_timestamp_en": datetime(2026, 11, 16, 15, 21, tzinfo=UTC),
        "source_url_en": "https://laws-lois.justice.gc.ca/eng/XML/A-0.6.xml",
        "unofficial_text_en": "# Act\n\n1 Text.", "unofficial_sections_en": json.dumps({"1": "Text."}),
        "upstream_license": "Open Government Licence", **kw,
    }


def _act(text: str, sections: dict[str, str]) -> RawDocument:
    meta = LegalDocumentMetadata(doc_id="act", source_path="a2aj-laws/x", citation="SC 2020, c 1", case_name="Test Act",
                                 jurisdiction="federal", doc_type="statute", dataset="a2aj-laws", extra={"sections": sections})
    return RawDocument(metadata=meta, text=text)


# ── Loader ────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(("given", "readable"), [
    ("https://laws-lois.justice.gc.ca/eng/XML/A-0.6.xml", "https://laws-lois.justice.gc.ca/eng/acts/A-0.6/"),
    ("https://www.ontario.ca/laws/api/v2/legislation/en/doc-search/statute/00a03", "https://www.ontario.ca/laws/statute/00a03"),
    ("https://www.bclaws.gov.bc.ca/civix/document/id/complete/statreg/96001_01/xml",
     "https://www.bclaws.gov.bc.ca/civix/document/id/complete/statreg/96001_01"),
    ("https://web2.gov.mb.ca/laws/statutes/ccsm/a001-5.php?lang=en", "https://web2.gov.mb.ca/laws/statutes/ccsm/a001-5.php?lang=en"),
])
def test_readable_url_per_source(given, readable):
    m = A2AJLawsLoader.to_document(_row(source_url_en=given)).metadata
    assert readable_url(given) == m.url == readable
    assert m.source_url == given


def test_federal_act_fields():
    doc = A2AJLawsLoader.to_document(_row(citation2_en="A-0.6"))
    m = doc.metadata
    assert (m.jurisdiction, m.doc_type, m.dataset, m.language) == ("federal", "statute", "a2aj-laws", "en")
    assert (m.alt_citation, m.year) == ("A-0.6", 2019)
    assert (m.document_date, m.text_as_of) == (date(2019, 6, 21), date(2026, 11, 16))
    assert m.decision_date is None and m.court is None and m.status is None
    assert doc.text == "# Act\n\n1 Text."


def test_year_only_from_the_citation():
    assert citation_year("CCSM c A1.5") is None
    assert citation_year("RSC 1985, c 1 (5th Supp)") == 1985
    m = A2AJLawsLoader.to_document(_row("LEGISLATION-MB", "CCSM c A1.5", "The Aboriginal Languages Recognition Act")).metadata
    assert m.year is None and m.jurisdiction == "MB"


def test_acts_sharing_a_citation_have_their_own_ids():
    names = ("Atlantic Canada Opportunities Agency Act", "Enterprise Cape Breton Corporation Act",
             "Government Organization Act, Atlantic Canada, 1987")
    ids = {A2AJLawsLoader.to_document(_row(citation="RSC 1985, c 41 (4th Supp)", name=n)).metadata.doc_id for n in names}
    assert len(ids) == 3


def test_missing_licence_is_filled_for_bc_only():
    assert A2AJLawsLoader.to_document(_row("LEGISLATION-BC", upstream_license=None)).metadata.license == BC_LICENSE
    assert A2AJLawsLoader.to_document(_row("LEGISLATION-ON", upstream_license=None)).metadata.license is None


def test_stubs_are_skipped_and_long_placeholder_acts_kept(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    rows = [
        _row(name="Live"),
        _row(name="Stub", unofficial_text_en="# Stub\n\n[Not included.]", unofficial_sections_en=None),
        _row(name="Repealed", unofficial_text_en="# Repealed\n\n1 [Repealed]" + " " * 1000, unofficial_sections_en='{"1": "[Repealed]"}'),
        _row(name="No sections", unofficial_text_en="# Agreement\n\n" + "words " * 300, unofficial_sections_en="{}"),
    ]
    folder = tmp_path / "LEGISLATION-FED"
    folder.mkdir()
    pq.write_table(pa.Table.from_pylist(rows), folder / "train.parquet")
    loader = A2AJLawsLoader()
    status = {d.metadata.case_name: d.metadata.status for d in loader.load(str(tmp_path))}
    assert status == {"Live": None, "Repealed": "no_live_sections", "No sections": None}
    assert [d.metadata.case_name for d in loader.skipped] == ["Stub"]


# ── Chunker ───────────────────────────────────────────────────────────────────

LONG = " ".join(f"Every person shall file return number {i} with the Minister." for i in range(60))
TEXT = f"""# Test Act

*SC 2020, c 1*

## PART I

## GENERAL

### Short title

1 This Act may be cited as the Test Act.

### Definitions

2 In this Act, "Minister" means the Minister of Tests.

3 [Repealed, 2021, c 4, s 1]

## PART II — Returns

### Returns

4 (1) {LONG}

### Penalty

5 A person who contravenes section 4 is liable to a fine.

## SCHEDULE

Form of return
"""
SECTIONS = {"1": "This Act may be cited as the Test Act.", "2": 'In this Act, "Minister" means the Minister of Tests.',
            "3": "[Repealed, 2021, c 4, s 1]", "4": f"(1) {LONG}", "5": "A person who contravenes section 4 is liable to a fine."}


def _assert_exact_cover(doc, chunks):
    covered = 0
    for c in chunks:
        assert c.text == doc.text[c.char_start:c.char_end]
        assert len(c.text) <= 1024
        assert c.char_start <= covered
        covered = max(covered, c.char_end)
    assert covered == len(doc.text)
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_chunks_cover_the_act_and_know_their_sections():
    doc = _act(TEXT, SECTIONS)
    chunks, missing = ActChunker().chunk_with_missing(doc)
    _assert_exact_cover(doc, chunks)
    assert missing == []
    assert chunks[0].section_labels == ["1", "2"]          # 3 is a placeholder: its text stays, its label doesn't
    assert "3 [Repealed" in chunks[0].text
    assert chunks[0].part_heading == "PART I — GENERAL"
    assert chunks[0].section_part is None
    first = chunks[0].sections[0]
    assert (first["label"], first["heading"]) == ("1", "Short title")
    assert "1 This Act may be cited" in doc.text[first["start"]:first["end"]]


def test_a_long_section_is_split_and_numbered():
    chunks = ActChunker().chunk(_act(TEXT, SECTIONS))
    split = [c for c in chunks if c.section_part]
    assert [c.section_part for c in split] == [f"{i}/{len(split)}" for i in range(1, len(split) + 1)]
    assert len(split) > 2
    assert {tuple(c.section_labels) for c in split} == {("4",)}
    assert {c.part_heading for c in split} == {"PART II — Returns"}
    assert chunks[-1].section_labels == ["5"]


def test_an_act_without_sections():
    doc = _act("# Agreement\n\n" + "The parties agree as follows. " * 120, {})
    chunks = ActChunker().chunk(doc)
    _assert_exact_cover(doc, chunks)
    assert len(chunks) > 1
    assert all(not c.section_labels and not c.sections and c.section_part is None and c.part_heading is None for c in chunks)


def test_a_section_that_is_not_in_the_text_is_reported():
    _, missing = ActChunker().chunk_with_missing(_act(TEXT, SECTIONS | {"99": "Words that are nowhere in the Act."}))
    assert missing == ["99"]


def test_part_headings_by_source_format():
    def headings(text):
        return [h for _, _, h in part_headings(text)]

    assert headings("## Part 1 — Interpretation\n\n### Definitions\n\n1 In") == ["Part 1 — Interpretation"]
    assert headings("### Division 2\n\n### Definitions\n\n1 In") == ["Division 2"]
    assert headings("text\n\nDivision 1 — Obtaining Access to Records\n\n### Rights") == ["Division 1 — Obtaining Access to Records"]
    assert headings("## 6 GENERAL\n\n### Limitation periods") == ["6 GENERAL"]             # New Brunswick
    assert headings("### Part I instead of cause of action\n\n12 The") == []              # a section's heading
    assert headings("### Part XXVII Criminal Code (Canada)\n\n12. (1) The") == []
    assert headings("| Part 1 | Traplines |\nPart III;\nPart 5 of the Act applies.") == []
    assert headings("## PART I\n\n1 A\n\n## SCHEDULE A\n\nForm") == ["PART I", None]


def test_text_to_embed_names_the_act():
    chunks = ActChunker().chunk(_act(TEXT, SECTIONS))
    assert embedding_text(chunks[0]) == f"Test Act (SC 2020, c 1), federal, sections 1 to 2\n{chunks[0].text}"
    assert embedding_text(chunks[-1]).startswith("Test Act (SC 2020, c 1), federal, section 5\n")
    plain = ActChunker().chunk(_act("# Agreement\n\nWords.", {}))[0]
    assert embedding_text(plain).startswith("Test Act (SC 2020, c 1), federal\n# Agreement")


# ── Index and evaluation ──────────────────────────────────────────────────────


class _Client:
    index_name = "test"

    def __init__(self):
        self.docs = []

    def bulk(self, actions):
        self.docs += [a["_source"] for a in actions]


def test_indexer_writes_statute_fields_only_when_present():
    client = _Client()
    act = A2AJLawsLoader.to_document(_row())
    case = RawDocument(metadata=LegalDocumentMetadata(source_path="case", citation="2020 ONCA 1"), text="A case.")
    chunks = ActChunker().chunk(act) + ActChunker().chunk(case)
    OpenSearchIndexer(client).index(chunks)
    statute, plain = client.docs
    assert statute["text_as_of"] == "2026-11-16" and statute["section_labels"] == ["1"] and statute["dataset"] == "a2aj-laws"
    assert "status" not in statute and "extra" not in statute
    assert not {"text_as_of", "sections", "section_labels", "license", "dataset"} & set(plain)


def test_aliases_must_match_one_law_on_each_side():
    law = RawDocument(metadata=LegalDocumentMetadata(doc_id="old", source_path="x", doc_type="statute", citation="Divorce Act, s 17"), text="")
    act = A2AJLawsLoader.to_document(_row(citation="RSC 1985, c 3", name="Divorce Act"))
    aliases = law_aliases([law], [act], {"Divorce Act, s 17": ["RSC 1985, c 3", "Divorce Act"]})
    assert aliases == {"old": act.metadata.doc_id}
    with pytest.raises(SystemExit):
        law_aliases([law], [], {"Divorce Act, s 17": ["RSC 1985, c 3", "Divorce Act"]})
    assert apply_aliases({"q": {"old", "case"}}, aliases) == {"q": {act.metadata.doc_id, "case"}}
