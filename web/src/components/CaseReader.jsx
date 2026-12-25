// Sources tab, right column: one case or law, opened at the passage that matched.
//
// The header says what it is, how much it counts in court and how it ended.  Below it, one
// part at a time: the text (matching passages shaded, the outcome marked), the facts of the
// case card, and related cases.  Laws have only their text.
//
// The text comes from GET /api/document/{doc_id} and is cached per doc for as
// long as the tab is open.  Card offsets (outcome.quote_at, disposition_hint.at)
// index the same text the reader shows.
import { useEffect, useRef, useState } from "react";
import { api } from "../api.js";
import { COURT_LEVELS, OUTCOME_GROUPS, bandOf, outcomeLabel, statutesOf } from "../lib/cases.js";
import { authorityOf } from "../lib/authority.js";
import { oldLawOf } from "../lib/oldLaws.js";
import { siteOf } from "../lib/links.js";
import { heatBlocks, nearParts } from "../lib/relevance.js";
import HighlightedText, { passageMarks } from "./HighlightedText.jsx";
import KeepButton from "./KeepButton.jsx";
import Meta from "./Meta.jsx";
import { Pending, Segmented } from "./primitives.jsx";

const LEVEL = Object.fromEntries(COURT_LEVELS.map((l) => [l.key, l.label]));
const GROUP = Object.fromEntries(OUTCOME_GROUPS.map((g) => [g.key, g.label]));
const PARTS = [{ value: "text", label: "Text" }, { value: "about", label: "About this case" }, { value: "related", label: "Related cases" }];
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
export default function CaseReader({ focus, caseInfo, passages, bands, province, links, colorFor, onOpenCase, onPassage, question, cases, jump, onBack, hidden, onClearFilters, isKept, onKeep }) {
  const [texts, setTexts] = useState({});
  const [similar, setSimilar] = useState({});
  const [error, setError] = useState("");
  const [part, setPart] = useState("text");
  const [goal, setGoal] = useState(null); // scroll here once the text shows: "decision" or a start offset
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
    if (part !== "related" || !focus || focus.doc_type === "statute" || similar[focus.doc_id]) return;
    const id = focus.doc_id;
    api.similarCases(id)
      .then((r) => setSimilar((cur) => ({ ...cur, [id]: r })))
      .catch((e) => setSimilar((cur) => ({ ...cur, [id]: { error: e.message } })));
  }, [focus?.doc_id, part]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    const box = readerRef.current;
    const mark = markRef.current;
    if (!box || !mark || goal) return;
    const top = box.scrollTop + mark.getBoundingClientRect().top - box.getBoundingClientRect().top;
    box.scrollTo({ top: top - box.clientHeight / 4 });
  }, [doc, focus?.evidence_id, part]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (!goal || part !== "text") return;
    const el = goal === "decision" ? decisionRef.current : readerRef.current?.querySelector(`[data-near="${goal}"]`);
    el?.scrollIntoView({ block: "center", behavior: "smooth" });
    setGoal(null);
  }, [goal, part]);

  useEffect(() => {
    const pane = paneRef.current;
    if (!jump || !pane) return;
    setPart("text");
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
  const outcome = !isStatute && outcomeLabel(card?.outcome);
  const at = passages.findIndex((p) => p.evidence_id === focus.evidence_id);
  const goTo = (target) => { setPart("text"); setGoal(target); };
  const scrollToStrip = (e) => {
    const box = e.currentTarget.getBoundingClientRect();
    const reader = readerRef.current;
    if (!reader) return;
    const f = Math.min(Math.max((e.clientY - box.top) / box.height, 0), 1);
    reader.scrollTo({ top: f * reader.scrollHeight - reader.clientHeight / 2, behavior: "smooth" });
  };

  return (
    <article className="src-reader" ref={paneRef}>
      {hidden && (
        <p className="reader-hidden">
          Not in the filtered list <button type="button" className="link" onClick={onClearFilters}>Clear the filters</button>
        </p>
      )}
      <button type="button" className="link reader-back" onClick={onBack}>↑ Back to the list</button>
      <header className="reader-head">
        <div className="reader-name">
          <h2 className="reader-title" ref={titleRef} tabIndex={-1}>{focus.case_name || focus.citation}</h2>
          <span className="toggles">
            <KeepButton item={{ type: "case", ref: focus.doc_id }} isKept={isKept} onKeep={onKeep} />
            {siteOf(focus.url) && <a className="pill" href={focus.url} target="_blank" rel="noreferrer">{siteOf(focus.url)} ↗</a>}
          </span>
        </div>
        <p className="muted">{[isStatute ? "Law" : focus.court, focus.citation !== focus.case_name && focus.citation].filter(Boolean).join(", ")}</p>
        <div className="reader-signs">
          <details key={focus.doc_id}><summary>{weight.label}</summary><p>{weight.note}</p></details>
          {oldLaw && (
            <details key={`old ${focus.doc_id}`}>
              <summary>Older law</summary>
              <p>It cites the {oldLaw.name}. The {oldLaw.now} took its place in {oldLaw.since}, so the rule may be different today.</p>
            </details>
          )}
          {outcome && (
            <span>
              <span className="muted">Outcome</span> <b>{outcome}</b>{" "}
              {decision && <button type="button" className="link" onClick={() => goTo("decision")}>Show in the text</button>}
            </span>
          )}
        </div>
      </header>
      {!isStatute && <Segmented label="Part of the case" options={PARTS} value={part} onChange={setPart} />}

      {part === "about" && !isStatute && (
        <dl className="case-facts">
          {card?.parties && partyText(card.parties) !== focus.case_name && <Fact label="Parties">{partyText(card.parties)}</Fact>}
          {card?.outcome && card.outcome.group !== "unknown" && <Fact label="What was decided">{GROUP[card.outcome.group]}</Fact>}
          {caseInfo?.court_level && caseInfo.court_level !== "unknown" && <Fact label="Court level">{LEVEL[caseInfo.court_level]}</Fact>}
          {(card?.decision_date || focus.year) && <Fact label="Decided">{card?.decision_date || focus.year}</Fact>}
          {card?.word_count != null && <Fact label="Length">{card.word_count.toLocaleString()} words</Fact>}
          {card?.registry && <Fact label="Registry">{card.registry}</Fact>}
          {statutes.length > 0 && (
            <Fact label="Laws">
              {statutes.slice(0, TOP_STATUTES).map((x) => x.label).join(", ")}
              {statutes.length > TOP_STATUTES && <span className="muted">, and {statutes.length - TOP_STATUTES} more</span>}
            </Fact>
          )}
          {card?.cited_count > 0 && <Fact label="Cites">{card.cited_count} cases</Fact>}
          {card?.self_represented && <Fact label="Without a lawyer">A party had no lawyer</Fact>}
        </dl>
      )}

      {part === "related" && !isStatute && (
        <div className="reader-related">
          {links?.count > 0 && (
            <CitationPanel cites={links.cites(focus.doc_id)} citedBy={links.citedBy(focus.doc_id)}
              colorFor={colorFor} onOpen={onOpenCase} />
          )}
          <SimilarCases found={similar[focus.doc_id]} cases={cases} onOpen={onOpenCase} />
        </div>
      )}

      {(part === "text" || isStatute) && (
        <>
          <div className="reader-bar">
            {passages.length > 1 ? (
              <span className="stepper" role="group" aria-label="Matching passages">
                <button type="button" className="icon-btn" aria-label="Previous passage" disabled={at <= 0} onClick={() => onPassage(passages[at - 1].evidence_id)}>‹</button>
                <span role="status">Matching passage {at + 1} of {passages.length}</span>
                <button type="button" className="icon-btn" aria-label="Next passage" disabled={at >= passages.length - 1} onClick={() => onPassage(passages[at + 1].evidence_id)}>›</button>
              </span>
            ) : <span>1 matching passage</span>}
            <KeepButton item={{ type: "quote", ref: focus.evidence_id }} isKept={isKept} onKeep={onKeep} className="link" label="Keep this passage" />
            {near.length > 0 && (
              <span className="reader-near">
                <i aria-hidden="true" /> Also close to your question
                {near.map((n, i) => (
                  <button key={n.start} type="button" className="link" aria-label={`Close part ${i + 1}, ${Math.round((n.start / doc.text.length) * 100)}% into the text`}
                    onClick={() => goTo(n.start)}>{i + 1}</button>
                ))}
              </span>
            )}
          </div>
          {error && <p className="error" role="alert">The text could not be loaded. <button type="button" className="link" onClick={load}>Try again</button></p>}
          {!doc && !error && <Pending label="Loading the text…" />}
          {doc && (
            <div className="reader" ref={readerRef} tabIndex={0} role="region" aria-label="Full text">
              <div className="minimap" onClick={heat.length ? scrollToStrip : undefined}
                title={heat.length ? "Darker is closer to your question. Click to jump there." : undefined}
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
        </>
      )}
    </article>
  );
}

// Which of this question's cases the open case cites, and which cite it.
function CitationPanel({ cites, citedBy, colorFor, onOpen }) {
  const list = (title, items) => items.length > 0 && (
    <div>
      <h3 className="h-sub">{title}</h3>
      <ul className="cite-list">
        {items.map((c) => <li key={c.doc_id}><CaseLink c={c} color={colorFor(c)} onOpen={onOpen} /></li>)}
      </ul>
    </div>
  );
  if (!cites.length && !citedBy.length) return null;
  return (
    <div className="cite-panel" aria-label="Citations among your sources">
      {list("It cites these sources", cites)}
      {list("These sources cite it", citedBy)}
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

function SimilarCases({ found, cases, onOpen }) {
  if (!found) return <Pending label="Finding similar cases…" />;
  if (found.error) return <p className="muted">Similar cases are not available right now.</p>;
  if (!found.similar?.length) return <p className="muted">No similar cases found.</p>;
  return (
    <section className="similar-cases" aria-label="Similar cases">
      <h3 className="h-sub">Similar in the whole collection</h3>
      <ul>
        {found.similar.map((c) => {
          const mine = cases.find((x) => x.doc_id === c.doc_id);
          return (
          <li key={c.doc_id}>
            <div className="similar-head">
              {mine ? <button type="button" className="link" onClick={() => onOpen(mine)}>{c.case_name || c.citation}</button>
                : c.url ? <a href={c.url} target="_blank" rel="noreferrer">{c.case_name || c.citation} ↗</a>
                : <span>{c.case_name || c.citation}</span>}
              <Meta className="small muted" items={[
                c.citation, c.card?.court_level && c.card.court_level !== "unknown" && LEVEL[c.card.court_level],
                c.card?.outcome?.group && c.card.outcome.group !== "unknown" && GROUP[c.card.outcome.group],
                mine && "In your sources",
              ]} />
            </div>
            {c.pair && (
              <details>
                <summary>Why it is similar</summary>
                <p className="small"><span className="lbl">This case</span> {c.pair.this.text}…</p>
                <p className="small"><span className="lbl">That case</span> {c.pair.other.text}…</p>
              </details>
            )}
          </li>
          );
        })}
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
