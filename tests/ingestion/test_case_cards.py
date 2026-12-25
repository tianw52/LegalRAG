"""Deterministic case-card extraction (legalrag/ingestion/case_cards.py).

Header strings are copied from real CanLegalRAGBench documents (BCSC, SKKB,
QCCS formats); no OpenSearch or dataset download needed.
"""

import pytest

from legalrag.ingestion.case_cards import (
    PROVINCE_CODES,
    _reviewed_origins,
    build_card,
    cited_cases,
    court_level,
    disposition_hint,
    header_fields,
    link_citations,
    origin,
    parties,
    StatuteLexicon,
    statutes_cited,
)
from legalrag.ingestion.canlegal_loader import CanLegalRAGBenchLoader

BCSC_HEAD = (
    "\n2014 BCSC 1455 Kramer v. Pearce Taylor Schneiderat\nIN THE SUPREME COURT OF BRITISH COLUMBIA\n"
    "Citation:\nKramer v. Pearce Taylor Schneiderat,\n2014 BCSC 1455\nDate: 20140731\nDocket: 38380\n"
    "Registry: Penticton\nBetween:\nGabriela Kramer\n"
)
SKKB_HEAD = (
    "KING’S\nBENCH FOR SASKATCHEWAN Citation: 2022 SKKB 227\nDate: 2022 10 17\n"
    "Docket: QBG-RG-00742-2020\nJudicial Centre: Regina BETWEEN:\nKELLY\nPANTELUK CONSTRUCTION LTD.\n"
    "PLAINTIFF\n- and - LLOYD’S UNDERWRITERS\nDEFENDANT\nCounsel: David\nL. Miachika for\nthe plaintiff\n"
)
QCCS_HEAD = "Droit de la famille — 151286 2015 QCCS 2521 SUPERIOR COURT DISTRICT OF MONTRÉAL N°\xa0: 500-04-061882-131 DATE\xa0: May 27, 2015 ____"
BCSC_JUDGE = "Registry: Vancouver\nRegina\nv.\nShu Tshung Wong\nBefore: The Honourable Mr. Justice Kent\nReasons for Judgment\n"


def test_header_bcsc_numeric_date_registry_docket():
    h = header_fields(BCSC_HEAD, 2014)
    assert h["decision_date"] == "2014-07-31"
    assert h["docket"] == "38380"
    assert h["registry"] == "Penticton"
    assert h["header_found"] is True


def test_header_sk_spaced_date_judicial_centre_counsel():
    h = header_fields(SKKB_HEAD, 2022)
    assert h["decision_date"] == "2022-10-17"
    assert h["docket"] == "QBG-RG-00742-2020"
    assert h["registry"] == "Regina"
    assert h["counsel_listed"] is True


def test_header_qc_month_name_date_with_nbsp():
    assert header_fields(QCCS_HEAD, 2015)["decision_date"] == "2015-05-27"


def test_header_date_from_another_year_is_not_the_decision_date():
    # e.g. the lower court's decision date quoted in the first lines
    assert header_fields(BCSC_HEAD, 2016)["decision_date"] is None


def test_header_judge_line_and_missing_header():
    assert header_fields(BCSC_JUDGE, 2017)["before"] == "The Honourable Mr. Justice Kent"
    stripped = header_fields("[1] The Applicant seeks judicial review of a decision dated March 26, 2024.", 2024)
    assert stripped["header_found"] is False and stripped["decision_date"] is None


def test_parties_types_and_reporter_suffix():
    p = parties("Law Society of Saskatchewan v. Abrametz, [2022] S.C.J. No. 29")
    assert (p["first"]["type"], p["second"]["name"], p["second"]["type"]) == ("organization", "Abrametz", "individual")
    p = parties("1392644 Ontario Inc. (Connor Homes) v. Canada (National Revenue)")
    assert (p["first"]["type"], p["second"]["type"]) == ("organization", "government")
    assert parties("Nightingale v. M.N.R.")["second"]["type"] == "government"
    assert parties("R. v. Wong")["first"]["type"] == "government"
    assert parties("Droit de la famille — 151286") is None
    assert parties("Tremblay v. M.N.R")["second"]["type"] == "government"
    assert parties("Maxwell v. British Columbia")["second"]["type"] == "government"
    assert parties("Gerdau Courtice Steel Inc. v. U.S.W.A., Local 8918")["second"]["type"] == "organization"
    assert parties("Sharma v. Yellow Cab Co., 1983 CanLII 47")["second"]["name"] == "Yellow Cab Co."


def test_header_values_stop_at_the_next_field():
    h = header_fields("Docket: 27321.\nRegistry: Calgary In the Court of Appeal\n"
                      "Before: The Honourable Madam Justice Neilson On appeal from\n", None)
    assert (h["docket"], h["registry"], h["before"]) == ("27321", "Calgary", "The Honourable Madam Justice Neilson")
    assert header_fields("Docket: AR18-30-09071 IN THE COURT", None)["docket"] == "AR18-30-09071"
    assert header_fields("File No. at the hearing", None)["docket"] is None
    panel = header_fields("Before: Justice Peter S. Glennie HEARING HELD: Saint John DATES OF HEARING: May 10", None)
    assert panel["before"] == "Justice Peter S. Glennie"


def test_court_level_codes_rules_and_statutes():
    assert court_level("SCC", "2022 SCC 29", "") == "apex"
    assert court_level("TCC", "2012 TCC 218", "") == "superior"
    assert court_level("SST", "", "") == "tribunal"
    assert court_level("UNKNOWN", "1986 CANLII 6775", "Wiebe Door Services Ltd. v. M.N.R. (F.C.A.)") == "appeal"
    assert court_level("UNKNOWN", "2025 CANLII 49004", "Carpenters v Daniatech") == "unknown"
    assert court_level("STATUTE", "RSC 1985 c I-5", "") == "n/a"


def test_cited_cases_dedup_and_exclude_own():
    text = "See Housen v. Nikolaisen, 2002 SCC 33, and 2002  SCC 33 again; compare 2019 SCC 65. This is 2022 SCC 29."
    assert cited_cases(text, "2022 SCC 29") == ["2002 SCC 33", "2019 SCC 65"]


def test_statutes_named_and_cleaned():
    text = ("Under the Employment Insurance Act, the claimant ... section 30 of the Employment Insurance Act; "
            "the Canadian Charter applies. Statutes and Regulations of Canada. The Act says nothing.")
    names = [s["name"] for s in statutes_cited(text)]
    assert names[0] == "Employment Insurance Act"
    assert "Canadian Charter of Rights and Freedoms" in names
    assert "Statutes and Regulations" not in names and "Act" not in names
    glued = ("Statutes and Regulations Cited Civil Code. G Judges and Taxing Officers Susan Wong Subjects Income Tax Act\n"
             "APPENDIX Youth Criminal Justice Act; the Canada Pension Plan and the Employment Insurance Act")
    assert {s["name"] for s in statutes_cited(glued)} == {
        "Civil Code", "Income Tax Act", "Youth Criminal Justice Act", "Employment Insurance Act"}
    refs = ("Title II of the Act applies. If the Rules allow it. Mr Simpson’s Charter rights. "
            "Ontario’s Residential Tenancies Act. Analogy With Her Powers Under the Privacy Act")
    assert {s["name"] for s in statutes_cited(refs)} == {"Residential Tenancies Act", "Privacy Act"}


def _by_name(statutes):
    return {s["name"]: s for s in statutes}


def test_statutes_long_titles_taken_whole():
    text = ("Parliament passed An Act to amend the Criminal Code (offences relating to conveyances), S.C. 2018, c. 21. "
            "See also An Act respecting citizenship, No. 34, 1st Sess. and Act to Amend the Criminal Code, 1985.")
    names = [s["name"] for s in statutes_cited(text)]
    assert "An Act to amend the Criminal Code" in names
    assert "An Act respecting citizenship" in names
    assert "An Act" not in names and "Criminal Code" not in names  # the title is not also a Criminal Code mention


def test_statutes_definitions_acronyms_and_dominant_references():
    text = ("Income Tax Act, R.S.C. 1985, c. 1 (5th Supp.) (the “Act”). Under s. 3 of the Act and s. 4 of the Act. "
            "The Youth Criminal Justice Act governs; the YCJA applies, but 2019 YCJA 5 is a citation, not the YCJA. "
            "The Criminal Code applies here; s. 718 of the Code sets the principles.")
    got = _by_name(statutes_cited(text))
    assert (got["Income Tax Act"]["mentions"], got["Income Tax Act"]["references"]) == (1, 2)
    assert got["Youth Criminal Justice Act"]["references"] == 2  # "2019 YCJA 5" is skipped
    assert got["Criminal Code"]["references"] == 1               # the only Code named: it dominates
    # Two Acts named equally often: an undefined "the Act" is credited to neither.
    split = _by_name(statutes_cited("The Privacy Act and the Access to Information Act. Section 2 of the Act."))
    assert split["Privacy Act"]["references"] == 0 and split["Access to Information Act"]["references"] == 0
    # A bracketed court code or unrelated acronym is not a definition of the name before it.
    near = _by_name(statutes_cited("Canadian Charter of Rights and Freedoms, R v Smith (SCC) and the SCC again."))
    assert near["Canadian Charter of Rights and Freedoms"]["references"] == 0


def test_statutes_jurisdiction_from_citation_prefix_and_case():
    text = ("Human Rights Code, R.S.O. 1990, c. H.19, and later the Human Rights Code, R.S.B.C. 1996, c. 210. "
            "The Human Rights Code again. Alberta’s Limitations Act. The Constitution Act, 1982 and Constitution Act, 1867. "
            "Family Law Act. Criminal Code. Re B.C. Motor Vehicle Act, 1985 CanLII 81 (SCC). "
            "The Charter of Rights and Freedoms. Employment Insurance Regulations.")
    got = {s["key"]: s for s in statutes_cited(text, case_jurisdiction="ON")}
    assert got["Human Rights Code|ON"]["mentions"] == 1
    assert got["Human Rights Code|BC"]["mentions"] == 2     # the uncited mention follows the nearest citation before it
    assert got["Human Rights Code|BC"]["label"] == "Human Rights Code (BC)"
    assert "Limitations Act|AB" in got
    assert {"Constitution Act, 1982|federal", "Constitution Act, 1867|federal"} <= set(got)
    assert "Family Law Act|ON" in got                      # no citation: the case's own province
    assert "Canadian Charter of Rights and Freedoms|federal" in got
    assert not any(k.startswith("Motor Vehicle Act") for k in got)  # a case name, not the statute
    lexicon = StatuteLexicon({"Criminal Code": 5, "Employment Insurance Act": 3},
                             {"Criminal Code": {"federal": 4}, "Employment Insurance Act": {"federal": 2}})
    fed = {s["key"] for s in statutes_cited(text, lexicon, case_jurisdiction="ON")}
    assert {"Criminal Code|federal", "Employment Insurance Regulations|federal"} <= fed  # federal-only in the corpus
    assert "Family Law Act|?" in {s["key"] for s in statutes_cited("Family Law Act.", lexicon, "federal")}


def test_statutes_noise_split_and_corpus_variants():
    text = ("Although the Income Tax Act applies. Unemployment Insurance Act and Employment Insurance Act. "
            "Our Charter. Why Rules matter. The Tribunal’s Rules. Rule 3 of the New Brunswick Rules of Court. "
            "Context of the Land Titles Act. Alberta Interpretation Act. Workers Compensation Act. EI Act.")
    names = {s["name"] for s in statutes_cited(text)}
    assert {"Income Tax Act", "Unemployment Insurance Act", "Employment Insurance Act",
            "Canadian Charter of Rights and Freedoms", "New Brunswick Rules of Court"} <= names
    assert not names & {"Why Rules", "Tribunal’s Rules", "Unemployment Insurance Act and Employment Insurance Act"}
    lexicon = StatuteLexicon({"Land Titles Act": 6, "Interpretation Act": 9, "Workers’ Compensation Act": 4,
                              "Employment Insurance Act": 30, "Context of the Land Titles Act": 1,
                              "Alberta Interpretation Act": 1, "Workers Compensation Act": 1}, {})
    tidy = {s["key"] for s in statutes_cited(text, lexicon)}
    assert {"Land Titles Act|?", "Interpretation Act|AB", "Workers’ Compensation Act|?",
            "Employment Insurance Act|?"} <= tidy
    assert not any(k.startswith(("Context of", "Alberta Interpretation", "EI Act")) for k in tidy)


def test_disposition_hint_takes_last_order_near_the_end():
    text = "x" * 5000 + " The motion is granted in part. [56] As such, this application will be dismissed, with costs."
    hint = disposition_hint(text)
    assert (hint["proceeding"], hint["verb"], hint["group"]) == ("application", "dismissed", "dismissed")
    assert text[hint["at"]:].startswith("application")
    assert disposition_hint("[1] Nothing decided here.") is None


@pytest.mark.parametrize(("court", "text", "provinces"), [
    # Supreme Court: the header line, in the wordings found in the corpus
    ("SCC", "on appeal from the court of appeal for ontario Criminal law — Young persons", ["ON"]),
    ("SCC", "ON APPEAL FROM THE COURT OF QUEEN'S BENCH, APPEAL SIDE, PROVINCE OF QUEBEC PRESENT: Kerwin C.J.", ["QC"]),
    ("SCC", "on appeal from the prince edward island supreme court, appeal division Constitutional law", ["PE"]),
    ("SCC", "on appeal from the courts of appeal for ontario and british columbia Criminal law", ["ON", "BC"]),
    ("SCC", "on appeal from the court of appeal for manitoba\non appeal from the court of appeal for british\ncolumbia Criminal", ["MB", "BC"]),
    # no header: the judgment's own heading for the court below
    ("SCC", "[1] It matters. III. Judicial History B. Ontario Court of Appeal, 2013 ONCA 180, 114 O.R. (3d) 779", ["ON"]),
    ("SCC", "B. Judgments Below (2) Nova Scotia Court of Appeal: 2013 NSCA 66", ["NS"]),
    # through the Federal Courts: no province, whatever is named later
    ("SCC", "on appeal from the federal court of appeal Labour relations — Quebec. Heard on appeal from the Court of Appeal for Ontario", None),
    # a province named in passing is not an origin
    ("SCC", "[22] In R. v. Weir, 2001 ABCA 181, the Alberta Court of Appeal confirmed the warrant.", None),
    # other federal courts and tribunals: where the case was heard
    ("TCC", "PLACE OF HEARING: Cranbrook, British Columbia DATE OF HEARING: September 1, 2005", ["BC"]),
    ("CHRT", "Place of Hearing: April 13 to 17, 2015 August 24 to 26, 2015 Toronto, Ontario Final written submissions", ["ON"]),
    ("FC", "PLACE OF HEARING: oTTAWA, ONTARIO Quebec, QUEBEC DATE OF HEARING: JUNE 10 TO 12, 2025", ["ON", "QC"]),
    ("FCA", "Heard at Winnipeg, Manitoba, on June 25, 2013. Judgment delivered at Ottawa, Ontario, on July 5", ["MB"]),
    ("TCC", "[1] These appeals were heard on common evidence at Bathurst, New Brunswick, on October 13, 2000.", ["NB"]),
    ("FC", "PLACE OF HEARING: HELD BY VIDEOCONFERENCE DATE OF HEARING: June 7, 2022 SOLICITORS: Toronto, Ontario", None),
    ("TCC", "PLACE OF HEARING: DATE OF HEARING: REASONS FOR ORDER BY: Webb J. Ontario", None),
    ("SST", "[1] The Claimant lives in Ontario.", None),
])
def test_origin_of_a_federal_case(court, text, provinces):
    text = "Some v. Case\n" + text
    got = origin(text, "x", court, "federal")
    assert (got and got["provinces"]) == provinces
    if got:
        assert got["basis"] == ("appeal" if court == "SCC" else "hearing")
        assert " ".join(text[got["quote"]["at"]:].split()).startswith(got["quote"]["text"])


def test_origin_is_only_for_federal_cases():
    assert origin("PLACE OF HEARING: Toronto, Ontario", "x", "ONSC", "ON") is None


def test_reviewed_origins():
    assert set(_reviewed_origins().values()) <= PROVINCE_CODES  # a bare ON in the YAML would be True
    assert origin("no court named", "2010 SCC 8", "SCC", "federal") == {"provinces": ["SK"], "basis": "appeal", "quote": None}


def test_build_card_matches_loader_ids_and_skips_benchmark_labels():
    row = {"citation": "2012 TCC 218", "name": "Nightingale v. M.N.R.", "original_source": "TCC", "year": 2012,
           "text": "[1] She testified that ... [2] The appeal is allowed.", "url": "https://x",
           "is_ground_truth": True, "ground_truth_query_ids": [1], "dataset_source": "annotator"}
    doc = CanLegalRAGBenchLoader._to_document(row)
    card = build_card(doc, "TCC", "annotator")
    assert card["doc_id"] == doc.metadata.doc_id
    assert card["court_level"] == "superior" and card["jurisdiction"] == "federal"
    assert card["evidence_mentions"]["testimony"] == 1
    assert card["disposition_hint"]["group"] == "allowed"
    assert "is_ground_truth" not in card and "ground_truth_query_ids" not in card


def test_link_citations_both_directions():
    a = {"doc_id": "a", "citation": "2002 SCC 33", "cited_cases": []}
    b = {"doc_id": "b", "citation": "2020 BCCA 1", "cited_cases": ["2002 SCC 33", "1999 ONCA 5"]}
    link_citations([a, b])
    assert b["cited_in_corpus"] == ["a"] and a["cited_by"] == ["b"] and a["cited_in_corpus"] == []
