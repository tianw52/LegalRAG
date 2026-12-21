// Sources tab, right column: one case or statute in full.
//
// Header (type, citation, court and level, year, passage id), the outcome
// (chip + group, "Jump to the decision"), a case card box (parties, length,
// decision date, registry, top statutes, cited cases; only facts the card
// has), "Cites" / "Cited by" among this question's cases (P5 B; click one to
// move along the chain), then the full text with every retrieved passage
// shaded by its relevance band and the decision sentence marked.
//
// The text comes from GET /api/document/{doc_id} and is cached per doc for as
// long as the tab is open.  Card offsets (outcome.quote_at, disposition_hint.at)
// index the same text the reader shows.
import { useEffect, useRef, useState } from "react";
import { api } from "../api.js";
import { COURT_LEVELS, OUTCOME_GROUPS, bandOf, statutesOf } from "../lib/cases.js";
import { GROUP_COLOR, jurisdictionGroup } from "../lib/jurisdiction.js";
import HighlightedText, { passageMarks } from "./HighlightedText.jsx";
import Meta from "./Meta.jsx";
import OutcomeChip from "./OutcomeChip.jsx";
import { CaseLink } from "./charts/MostCited.jsx";
import { Pending } from "./primitives.jsx";

const LEVEL = Object.fromEntries(COURT_LEVELS.map((l) => [l.key, l.label]));
const GROUP = Object.fromEntries(OUTCOME_GROUPS.map((g) => [g.key, g.label]));
const TOP_STATUTES = 5;
const PARTY_TYPE = { government: "government", organization: "organization", anonymized: "name withheld" };

// Where the result is stated: the verified outcome quote, else the regex hint.
function decisionRange(card) {
  const o = card?.outcome;
  if (o?.verified && o.quote_at != null && o.quote) return { start: o.quote_at, end: o.quote_at + o.quote.length };
  const h = card?.disposition_hint;
  if (h?.at != null && h.quote) return { start: h.at, end: h.at + h.quote.length };
  return null;
}

// links: lib/profile.js citationLinks() over the question's cases (none → no panel).
export default function CaseReader({ focus, caseInfo, passages, bands, province, links, colorFor, onOpenCase }) {
  const [texts, setTexts] = useState({}); // doc_id → document
  const [error, setError] = useState("");
  const markRef = useRef(null);
  const decisionRef = useRef(null);
  const doc = focus ? texts[focus.doc_id] : null;

  useEffect(() => {
    if (!focus || texts[focus.doc_id]) return;
    setError("");
    api.document(focus.doc_id)
      .then((d) => setTexts((cur) => ({ ...cur, [focus.doc_id]: d })))
      .catch((e) => setError(e.message));
  }, [focus?.doc_id]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    markRef.current?.scrollIntoView({ block: "center", behavior: "smooth" });
  }, [doc, focus?.evidence_id]);

  if (!focus) return <article className="src-reader"><p className="muted">Pick a case to read it.</p></article>;

  const card = caseInfo?.card;
  const isStatute = focus.doc_type === "statute";
  const shaded = passages.map((p) => ({ ...p, band: bandOf(p.rerank_score, bands) }));
  const decision = doc ? decisionRange(card) : null;
  const statutes = caseInfo ? statutesOf(caseInfo) : [];

  return (
    <article className="src-reader" aria-live="polite">
      <header className="reader-head">
        <div className="grow">
          <span className="lbl inline">
            <i className="dot" style={{ background: GROUP_COLOR[jurisdictionGroup(focus.jurisdiction, province)] }} />
            <Meta items={[
              isStatute ? "Statute" : "Decision", focus.citation, focus.court,
              !isStatute && caseInfo?.court_level && caseInfo.court_level !== "unknown" && LEVEL[caseInfo.court_level],
              focus.year, focus.evidence_id,
            ]} />
          </span>
          <h2 className="reader-title">{focus.case_name || focus.citation}</h2>
        </div>
        {focus.url && <a className="pill" href={focus.url} target="_blank" rel="noreferrer">CanLII ↗</a>}
      </header>

      {!isStatute && card && (
        <section className="case-card" aria-label="Case card">
          {card.outcome && (
            <div className="case-card-outcome">
              <OutcomeChip outcome={card.outcome} />
              {card.outcome.group !== "unknown" && <span className="small muted">{GROUP[card.outcome.group]}</span>}
              {decision && (
                <button type="button" className="link small"
                  onClick={() => decisionRef.current?.scrollIntoView({ block: "center", behavior: "smooth" })}>
                  Jump to the decision ↓
                </button>
              )}
            </div>
          )}
          <dl className="case-facts">
            {card.parties && <Fact label="Parties">{partyText(card.parties)}</Fact>}
            {card.word_count != null && <Fact label="Length">{card.word_count.toLocaleString()} words</Fact>}
            {card.decision_date && <Fact label="Decided">{card.decision_date}</Fact>}
            {card.registry && <Fact label="Registry">{card.registry}</Fact>}
            {statutes.length > 0 && (
              <Fact label="Statutes">
                {statutes.slice(0, TOP_STATUTES).map((x) => x.label).join(", ")}
                {statutes.length > TOP_STATUTES && <span className="muted">, and {statutes.length - TOP_STATUTES} more</span>}
              </Fact>
            )}
            {card.cited_count > 0 && <Fact label="Cites">{card.cited_count} cases</Fact>}
            {card.self_represented && <Fact label="Note">A party was self-represented</Fact>}
          </dl>
          {links?.count > 0 && (
            <CitationPanel cites={links.cites(focus.doc_id)} citedBy={links.citedBy(focus.doc_id)}
              colorFor={colorFor} onOpen={onOpenCase} />
          )}
        </section>
      )}

      {error && <p className="error small">{error}</p>}
      {!doc && !error && <Pending label="Loading document…" />}
      {doc && (
        <div className="reader">
          <div className="minimap" aria-hidden="true">
            {passageMarks(doc.text.length, shaded).map((m) => (
              <i key={m.id} className={`${m.id === focus.evidence_id ? "focus" : ""} ${m.band ? `band-${m.band}` : ""}`}
                style={{ top: `${m.top}%` }} />
            ))}
          </div>
          <div className="reader-text">
            <HighlightedText text={doc.text} passages={shaded} focusId={focus.evidence_id} markRef={markRef}
              decision={decision && { ...decision, ref: decisionRef }} />
          </div>
        </div>
      )}
    </article>
  );
}

// P5 B: which of this question's cases the open case cites, and which cite it.
function CitationPanel({ cites, citedBy, colorFor, onOpen }) {
  const list = (items) => (items.length ? (
    <ul className="cite-list">
      {items.map((c) => <li key={c.doc_id}><CaseLink c={c} color={colorFor(c)} onOpen={onOpen} /></li>)}
    </ul>
  ) : <p className="small muted">None</p>);
  return (
    <div className="cite-panel" aria-label="Citations among these results">
      <div>
        <h3 className="lbl">Cites {cites.length} of these results</h3>
        {list(cites)}
      </div>
      <div>
        <h3 className="lbl">Cited by {citedBy.length} of these results</h3>
        {list(citedBy)}
      </div>
    </div>
  );
}

function Fact({ label, children }) {
  return (
    <div className="case-fact">
      <dt className="lbl">{label}</dt>
      <dd>{children}</dd>
    </div>
  );
}

function partyText(parties) {
  const side = (p) => (p ? `${p.name}${PARTY_TYPE[p.type] ? ` (${PARTY_TYPE[p.type]})` : ""}` : "unknown");
  return `${side(parties.first)} v. ${side(parties.second)}`;
}
