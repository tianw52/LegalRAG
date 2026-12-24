"""How much weight a source carries for courts in the user's province.

Canadian courts must follow the courts above them (stare decisis, R. v. Comeau, 2018 SCC 15);
judges of the same court usually follow each other (R. v. Sullivan, 2022 SCC 19); decisions from
another province can only persuade.  Worked out from the court, never by the model.

The web app has the same rules in ``web/src/lib/authority.js``; both are tested against
``tests/fixtures/authority_cases.json``.
"""

from __future__ import annotations

from legalrag.explore.schemas import Evidence
from legalrag.ingestion.case_cards import court_level

BELOW_APPEAL = {"ONSCDC"}


def weight(*, doc_type: str | None, level: str, code: str | None, jurisdiction: str | None,
           province: str | None) -> str:
    """law, must, federal, usual, helps or elsewhere (see WEIGHTS in web/src/lib/authority.js)."""
    federal = jurisdiction == "federal"
    own = not province or province == "all" or jurisdiction == province
    apex = level == "apex" or code == "SCC"
    if not apex and jurisdiction in {None, "", "unknown"}:
        return "helps"
    if doc_type == "statute":
        return "law" if federal or own else "elsewhere"
    if apex:
        return "must"
    if level == "unknown" or not (federal or own):
        return "helps"
    if level == "appeal" and code not in BELOW_APPEAL:
        return "federal" if federal else "must"
    return "usual" if level in {"appeal", "superior"} else "helps"


def weight_text(ev: Evidence, province: str | None) -> str:
    """The weight in words, for the source's header in the chat prompt."""
    level = court_level(ev.court_abbrev, ev.citation or "", ev.case_name or "")
    key = weight(doc_type=ev.doc_type, level=level, code=ev.court_abbrev, jurisdiction=ev.jurisdiction, province=province)
    here = province if province and province != "all" else ev.jurisdiction
    where = "federal courts" if ev.jurisdiction == "federal" else f"courts in {here}"
    if key == "must":
        return f"lower {where} must follow it" if level == "appeal" else "every court in Canada must follow it"
    return {
        "law": "written law",
        "federal": "federal courts and tribunals must follow it, provincial courts do not have to",
        "usual": f"usually followed by {where}, not binding on judges of the same court",
        "helps": "not binding, can persuade",
        "elsewhere": f"law of {ev.jurisdiction}, does not apply in {here}",
    }[key]
