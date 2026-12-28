"""Loader for the English Acts of a2aj/canadian-laws (one parquet file per jurisdiction).

One ``RawDocument`` per Act.  The text is ``unofficial_text_en`` unchanged, so character offsets
stay exact; the section texts go to ``metadata.extra["sections"]`` for the :class:`ActChunker`.
A field the source doesn't give is left empty.

Dataset: https://huggingface.co/datasets/a2aj/canadian-laws
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from legalrag.core.interfaces import BaseLoader
from legalrag.core.models import LegalDocumentMetadata, RawDocument, stable_id
from legalrag.ingestion.act_chunker import is_placeholder

logger = logging.getLogger(__name__)

HF_REPO_ID = "a2aj/canadian-laws"
STUB_MAX_CHARS = 1000
NO_LIVE_SECTIONS = "no_live_sections"
# The dataset leaves the licence empty for British Columbia
BC_LICENSE = "King's Printer Licence – British Columbia (https://www.bclaws.gov.bc.ca/standards/Licence.html)"

_YEAR = re.compile(r"\b(?:1[89]|20)\d\d\b")
_FEDERAL_XML = re.compile(r"^https://laws-lois\.justice\.gc\.ca/eng/XML/(.+)\.xml$")
_ONTARIO_API = re.compile(r"^https://www\.ontario\.ca/laws/api/v2/legislation/en/doc-search/statute/(.+)$")
_BC_XML = re.compile(r"^(https://www\.bclaws\.gov\.bc\.ca/.+)/xml$")


def readable_url(url: str) -> str:
    """The page a person can read, for the sources that give a machine format; others unchanged."""
    if m := _FEDERAL_XML.match(url):
        return f"https://laws-lois.justice.gc.ca/eng/acts/{m.group(1)}/"
    if m := _ONTARIO_API.match(url):
        return f"https://www.ontario.ca/laws/statute/{m.group(1)}"
    if m := _BC_XML.match(url):
        return m.group(1)
    return url


def citation_year(citation: str) -> int | None:
    """The year in the citation; None when there is none (Manitoba: ``CCSM c A1.5``)."""
    m = None if citation.startswith("CCSM") else _YEAR.search(citation)
    return int(m.group(0)) if m else None


def jurisdiction_of(dataset: str) -> str:
    code = dataset.removeprefix("LEGISLATION-")
    return "federal" if code == "FED" else code


def _all_placeholders(sections: dict[str, str]) -> bool:
    return all(is_placeholder(str(body)) for body in sections.values())


class A2AJLawsLoader(BaseLoader):
    """Load every ``LEGISLATION-*/train.parquet`` under a folder, or one such file.

    Stubs (no live section and under 1,000 characters, e.g. "[Not included.]") are skipped and
    kept in :attr:`skipped`.
    """

    def __init__(self) -> None:
        self.skipped: list[RawDocument] = []

    def load(self, source: str) -> list[RawDocument]:
        import pyarrow.parquet as pq

        path = Path(source)
        files = [path] if path.is_file() else sorted(path.glob("LEGISLATION-*/train.parquet"))
        if not files:
            raise FileNotFoundError(f"No LEGISLATION-*/train.parquet under {path}")
        self.skipped = []
        docs: list[RawDocument] = []
        for file in files:
            for row in pq.read_table(file).to_pylist():
                doc = self.to_document(row)
                if _all_placeholders(doc.metadata.extra["sections"]) and len(doc.text) < STUB_MAX_CHARS:
                    self.skipped.append(doc)
                    logger.info("Skipped stub: %s %s", doc.metadata.citation, doc.metadata.case_name)
                else:
                    docs.append(doc)
        logger.info("Loaded %d Acts from %d files, %d stubs skipped", len(docs), len(files), len(self.skipped))
        return docs

    @staticmethod
    def to_document(row: dict) -> RawDocument:
        dataset, citation, name = row["dataset"], row["citation_en"], row["name_en"]
        sections = json.loads(row["unofficial_sections_en"] or "{}") or {}
        text, scraped, dated = row["unofficial_text_en"], row["scraped_timestamp_en"], row["document_date_en"]
        meta = LegalDocumentMetadata(
            # Not the citation alone: three federal Acts share "RSC 1985, c 41 (4th Supp)"
            doc_id=stable_id("a2aj-law", dataset, citation, name),
            source_path=f"a2aj-laws/{dataset}/{citation}/{name}",
            doc_type="statute",
            citation=citation,
            alt_citation=row["citation2_en"] or None,
            case_name=name,
            jurisdiction=jurisdiction_of(dataset),
            year=citation_year(citation),
            document_date=dated.date() if dated else None,
            text_as_of=scraped.date() if scraped else None,
            status=NO_LIVE_SECTIONS if sections and _all_placeholders(sections) else None,
            url=readable_url(row["source_url_en"]) if row["source_url_en"] else None,
            source_url=row["source_url_en"] or None,
            license=row["upstream_license"] or (BC_LICENSE if dataset == "LEGISLATION-BC" else None),
            dataset="a2aj-laws",
            language="en",
            extra={"sections": sections},
        )
        return RawDocument(metadata=meta, text=text)
