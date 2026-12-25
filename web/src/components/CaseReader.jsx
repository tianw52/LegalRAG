// Sources tab, right column: one case or statute in full.
//
// Header (type, citation, court and level, year, passage id), the outcome
// (chip + group, "Jump to the decision"), a case card box (parties, length,
// decision date, registry, top statutes, cited cases; only facts the card
// has), "Cites" / "Cited by" among this question's cases (click one to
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
import { authorityOf } from "../lib/authority.js";
import { oldLawOf } from "../lib/oldLaws.js";
import { siteOf } from "../lib/links.js";
import { heatBlocks, nearParts } from "../lib/relevance.js";
import HighlightedText, { passageMarks } from "./HighlightedText.jsx";
import KeepButton from "./KeepButton.jsx";
import Meta from "./Meta.jsx";
import OutcomeChip from "./OutcomeChip.jsx";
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
export default function CaseReader({ focus, caseInfo, passages, bands, province, links, colorFor, onOpenCase, question, runDocs, jump, onBack, hidden, onClearFilters, isKept, onKeep }) {
  const [texts, setTexts] = useState({});
  const [similar, setSimilar] = useState({});
  const [error, setError] = useState("");
  const markRef = useRef(null);
  const decisionRef = useRef(null);
  const readerRef = useRef(null);
  const paneRef = useRef(null);
  const titleRef = useRef(null);
  const doc = focus ? texts[focus.doc_id] : null;

  const load = () => {
    if (!focus || texts[focus.doc_id]) return;
    setError("");
    api.document(focus.doc_id, question)
      .then((d) => setTexts((cur) => ({ ...cur, [focus.doc_id]: d })))
      .catch((e) => setError(e.message));
  };
  useEffect(load, [focus?.doc_id]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (!focus || focus.doc_type === "statute" || similar[focus.doc_id]) return;
    const id = focus.doc_id;
    api.similarCases(id)
      .then((r) => setSimilar((cur) => ({ ...cur, [id]: r })))
      .catch((e) => setSimilar((cur) => ({ ...cur, [id]: { error: e.message } })));
  }, [focus?.doc_id]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    const box = readerRef.current;
    const mark = markRef.current;
    if (!box || !mark) return;
    const top = box.scrollTop + mark.getBoundingClientRect().top - box.getBoundingClientRect().top;
    box.scrollTo({ top: top - box.clientHeight / 4 });
  }, [doc, focus?.evidence_id]);

  useEffect(() => {
    const pane = paneRef.current;
    if (!jump || !pane) return;
    pane.scrollTop = 0;
    const stacked = pane.getBoundingClientRect().top >= pane.previousElementSibling.getBoundingClientRect().bottom - 1;
    if (!stacked) return;
    pane.scrollIntoView({ block: "start" });
    titleRef.current?.focus({ preventScroll: true });
  }, [jump]);

  if (!focus) return <article className="src-reader"><p className="muted">Pick a case to read it.</p></article>;

  const card = caseInfo?.card;
  const isStatute = focus.doc_type === "statute";
  const shaded = passages.map((p) => ({ ...p, band: bandOf(p.rerank_score, bands) }));
  const decision = doc ? decisionRange(card) : null;
  const statutes = caseInfo ? statutesOf(caseInfo) : [];
  const oldLaw = caseInfo && oldLawOf(caseInfo);
  const weight = authorityOf(caseInfo || focus, province);
  const near = doc?.relevance ? nearParts(doc.relevance, passages) : [];
  const heat = doc?.relevance ? heatBlocks(doc.relevance, doc.text.length) : [];
  const goTo = (start) =>
    readerRef.current?.querySelector(`[data-near="${start}"]`)?.scrollIntoView({ block: "center", behavior: "smooth" });
  const scrollToStrip = (e) => {
    const box = e.currentTarget.getBoundingClientRect();
    const reader = readerRef.current;
    if (!reader) return;
    const f = Math.min(Math.max((e.clientY - box.top) / box.height, 0), 1);
    reader.scrollTo({ top: f * reader.scrollHeight - reader.clientHeight / 2, behavior: "smooth" });
  };

  return (
    <article className="src-reader" aria-live="polite" ref={paneRef}>
      {hidden && (
        <p className="reader-hidden">
          Not in the filtered list <button type="button" className="link" onClick={onClearFilters}>Clear filters</button>
        </p>
      )}
      <div className="reader-nav">
        <button type="button" className="link small reader-back" onClick={onBack}>↑ Back to the list</button>
        {doc && focus.char_start != null && (
          <button type="button" className="link small reader-passage" onClick={() => markRef.current?.scrollIntoView({ block: "center" })}>
            Go to passage {focus.evidence_id} ↓
          </button>
        )}
      </div>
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
          <h2 className="reader-title" ref={titleRef} tabIndex={-1}>{focus.case_name || focus.citation}</h2>
          <p className="small reader-weight"><b className={`weight w-${weight.key}`}>{weight.label}</b> {weight.note}</p>
          {oldLaw && (
            <p className="small reader-weight">
              <b className="weight w-old">Older law</b> It cites the {oldLaw.name}. The {oldLaw.now} took its place in {oldLaw.since}, so the rule may be different today.
            </p>
          )}
        </div>
        <span className="toggles">
          <KeepButton item={{ type: "quote", ref: focus.evidence_id }} isKept={isKept} onKeep={onKeep} />
          {siteOf(focus.url) && <a className="pill" href={focus.url} target="_blank" rel="noreferrer">{siteOf(focus.url)} ↗</a>}
        </span>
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

      {error && <p className="error small" role="alert">The text could not be loaded. <button type="button" className="link" onClick={load}>Try again</button></p>}
      {!doc && !error && <Pending label="Loading document…" />}
      {near.length > 0 && (
        <section className="near-parts" aria-label="Other parts close to the question">
          <p className="lbl">Also close to your question, not in the sources</p>
          <ul>
            {near.map((n) => (
              <li key={n.start}>
                <button type="button" className="link small" data-start={n.start} onClick={() => goTo(n.start)}>
                  {Math.round((n.start / doc.text.length) * 100)}% into the text ↓
                </button>{" "}
                <span className="small muted">{doc.text.slice(n.start, n.start + 140).trim()}…</span>
              </li>
            ))}
          </ul>
        </section>
      )}
      {doc && (
        <div className="reader" ref={readerRef}>
          <div className="minimap" onClick={heat.length ? scrollToStrip : undefined}
            title={heat.length ? "Darker = closer to your question's topic. Click to jump there." : undefined}
            aria-hidden="true">
            {heat.map((h) => (
              <b key={h.start} className="heat" style={{ top: `${h.top}%`, height: `${h.height}%`, opacity: h.opacity }} />
            ))}
            {passageMarks(doc.text.length, shaded).map((m) => (
              <i key={m.id} className={`${m.id === focus.evidence_id ? "focus" : ""} ${m.band ? `band-${m.band}` : ""}`}
                style={{ top: `${m.top}%` }} />
            ))}
          </div>
          <div className="reader-text">
            <HighlightedText text={doc.text} passages={shaded} focusId={focus.evidence_id} markRef={markRef}
              decision={decision && { ...decision, ref: decisionRef }} near={near} />
          </div>
        </div>
      )}
      {!isStatute && <SimilarCases found={similar[focus.doc_id]} runDocs={runDocs} />}
    </article>
  );
}

// Which of this question's cases the open case cites, and which cite it.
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

// A case name as a button: colour dot, name, citation and year.
function CaseLink({ c, color, onOpen }) {
  return (
    <button type="button" className="case-link" onClick={() => onOpen(c)}>
      <i className="dot" style={{ background: color }} />
      <span className="case-link-name">{c.case_name || c.citation}</span>
      <span className="small muted">{[c.citation, c.year].filter(Boolean).join(", ")}</span>
    </button>
  );
}

function SimilarCases({ found, runDocs }) {
  if (!found) return <Pending label="Finding similar cases…" />;
  if (found.error) return null;
  if (!found.similar?.length) return null;
  return (
    <section className="similar-cases" aria-label="Similar cases">
      <p className="lbl">Cases that discuss similar things (whole collection)</p>
      <ul>
        {found.similar.map((c) => (
          <li key={c.doc_id}>
            <div className="similar-head">
              {c.url ? <a href={c.url} target="_blank" rel="noreferrer">{c.case_name || c.citation} ↗</a>
                : <span>{c.case_name || c.citation}</span>}
              <Meta className="small muted" items={[
                c.citation, c.card?.court_level && c.card.court_level !== "unknown" && LEVEL[c.card.court_level],
                c.year, c.card?.outcome?.group && c.card.outcome.group !== "unknown" && GROUP[c.card.outcome.group],
                runDocs?.has(c.doc_id) && "also in these sources",
              ]} />
            </div>
            {c.pair && (
              <details>
                <summary className="small">Why: the closest passages</summary>
                <p className="small"><span className="lbl">This case</span> {c.pair.this.text}…</p>
                <p className="small"><span className="lbl">That case</span> {c.pair.other.text}…</p>
              </details>
            )}
          </li>
        ))}
      </ul>
    </section>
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
