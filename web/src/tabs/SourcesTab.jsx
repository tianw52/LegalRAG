// Sources: every retrieved case and statute (design: "Cases hub" canvas,
// docs/case_views_implementation.md step 4).
//
//   left    facets (jurisdiction, weight in court, court level, outcome, type,
//           cases where someone had no lawyer); counts follow the other filters
//   centre  relevance strip + case table (Relevance, Case, Court and level, Year, Length,
//           Outcome, Where the matches are; sort by relevance or year from the header),
//           weak cases faded
//   right   CaseReader: the focused case's card, outcome, cites / cited by and full text
//
// Filters live on the run (run.filter, run.colorBy) so the Case Hub
// shares them.  Relevance = best passage score; bands are the question's own
// (lib/cases.js).  Old demos without cards or bands still render.
import { useRef, useState } from "react";
import CaseReader from "../components/CaseReader.jsx";
import FacetList from "../components/FacetList.jsx";
import FilterBar from "../components/FilterBar.jsx";
import Meta from "../components/Meta.jsx";
import OutcomeChip from "../components/OutcomeChip.jsx";
import MatchPositions from "../components/charts/MatchPositions.jsx";
import RelevanceStrip from "../components/charts/RelevanceStrip.jsx";
import { Pending, TabHead } from "../components/primitives.jsx";
import {
  COURT_LEVELS, FACET_TITLE, caseColor, courtOrPlace, facetCounts, filterCases, hasOutcomes, runBands, runCases,
} from "../lib/cases.js";
import { authorityOf } from "../lib/authority.js";
import { oldLawOf } from "../lib/oldLaws.js";
import { citationLinks, lengthPos, passagePositions, shortCount } from "../lib/profile.js";
import { runPassages } from "../lib/stats.js";

const FACETS = ["jurisdiction", "weight", "court_level", "outcome", "doc_type", "self_rep"];
const LEVEL = Object.fromEntries(COURT_LEVELS.map((l) => [l.key, l.label]));
// Sortable columns (descending); ties keep the server's order.
const SORT = {
  relevance: (a, b) => (b.relevance ?? -1) - (a.relevance ?? -1),
  year: (a, b) => (b.year ?? 0) - (a.year ?? 0),
};

export default function SourcesTab({
  run, province, provinceLabel, focusId, setFocusId, jump, filter, setFilter, colorBy, setColorBy, isKept, onKeep,
}) {
  const [order, setOrder] = useState("relevance");
  const listRef = useRef(null);
  const cases = runCases(run);
  const passages = runPassages(run);
  const bands = runBands(run);
  const topic = run.plan?.topic || "Sources";

  if (!passages.length) {
    return <><TabHead title={topic} /><section className="band"><Pending label="Retrieving sources…" /></section></>;
  }

  const outcomes = hasOutcomes(cases);
  const facets = FACETS.filter((k) => k !== "outcome" || outcomes);
  const opts = { province, provinceLabel };
  const shown = filterCases(cases, filter, opts).slice().sort(SORT[order]);
  const focus = passages.find((p) => p.evidence_id === focusId) || passages.find((p) => p.doc_id === shown[0]?.doc_id) || passages[0];
  const focusCase = cases.find((c) => c.doc_id === focus?.doc_id);
  const strong = cases.filter((c) => c.band === "strong").length;
  const colorFor = (c) => caseColor(c, colorBy, province);
  const links = citationLinks(cases); // over the whole question, not the filtered list
  const openCase = (c) => setFocusId(c.evidence_ids[0]);
  const backToList = () => {
    const row = listRef.current?.querySelector("li.open .case-row");
    (row || listRef.current)?.scrollIntoView({ block: row ? "center" : "start" });
    row?.focus({ preventScroll: true });
  };

  return (
    <>
      <TabHead title={topic}>
        <Meta className="lbl" items={[
          `Shown ${shown.length} of ${cases.length}`,
          bands && `${strong} strong ${strong === 1 ? "match" : "matches"}`,
          `${passages.length} passages`,
        ]} />
      </TabHead>
      <FilterBar filter={filter} onFilter={setFilter} listed={facets} provinceLabel={provinceLabel}
        colorBy={colorBy} onColorBy={outcomes ? setColorBy : null} />
      <div className="sources">
        <aside className="src-filters" aria-label="Filters">
          {facets.map((k) => (
            <FacetList key={k} title={FACET_TITLE[k]} items={facetCounts(cases, k, filter, opts)}
              selected={filter[k] ?? null} onSelect={(v) => setFilter({ ...filter, [k]: v })} />
          ))}
          <p className="small muted">Counts update with the other filters.</p>
        </aside>

        <section className="src-docs" ref={listRef}>
          <div className="src-docs-head">
            <div className="row baseline">
              <h2 className="lbl grow">Relevance (best passage score)</h2>
              {bands && (
                <span className="small muted">
                  Dashed lines: strong from {bands.strong.toFixed(2)}, related from {bands.related.toFixed(2)} for this question
                </span>
              )}
            </div>
            <RelevanceStrip cases={shown} bands={bands} selectedId={focus?.doc_id} colorFor={colorFor}
              onSelect={(c) => setFocusId(c.evidence_ids[0])} />
          </div>
          {shown.length === 0 ? (
            <p className="src-empty muted">No case matches these filters. <button type="button" className="link" onClick={() => setFilter({})}>Clear filters</button></p>
          ) : (
            <div className="case-table" role="table" aria-label="Cases">
              <div className="case-head lbl" role="row">
                <SortHead id="relevance" label="Relevance" order={order} setOrder={setOrder} />
                <span role="columnheader">Case</span>
                <span role="columnheader">Court and level</span>
                <SortHead id="year" label="Year" order={order} setOrder={setOrder} />
                <span role="columnheader" title="Words, log scale">Length</span>
                <span role="columnheader">Outcome</span>
                <span role="columnheader" title="Each tick is a retrieved passage, from the start (left) to the end (right) of the text">Where it matches</span>
              </div>
              <ul className="case-rows">
                {shown.map((c) => (
                  <CaseRow key={c.doc_id} c={c} on={focus?.doc_id === c.doc_id} focusId={focus?.evidence_id}
                    color={colorFor(c)} weight={authorityOf(c, province)} setFocusId={setFocusId} bands={bands}
                    positions={passagePositions(c, passages)} />
                ))}
              </ul>
            </div>
          )}
        </section>

        <CaseReader focus={focus} caseInfo={focusCase} bands={bands} province={province}
          question={run.query?.reformulated || run.question} runDocs={new Set(cases.map((c) => c.doc_id))}
          passages={passages.filter((p) => p.doc_id === focus?.doc_id)}
          links={links} colorFor={colorFor} onOpenCase={openCase} jump={jump} onBack={backToList}
          hidden={focusCase != null && !shown.includes(focusCase)} onClearFilters={() => setFilter({})}
          isKept={isKept} onKeep={onKeep} />
      </div>
    </>
  );
}

function SortHead({ id, label, order, setOrder }) {
  const on = order === id;
  return (
    <button type="button" role="columnheader" aria-sort={on ? "descending" : "none"}
      className={`sort-head ${on ? "on" : ""}`} onClick={() => setOrder(id)}>
      {label}{on && <span aria-hidden="true"> ↓</span>}
    </button>
  );
}

// One table row: relevance (number + bar), case (name + citation), court and level,
// year, length (words + log-scale mini bar), outcome chip, where the passages sit in
// the text.  The open row lists its passages.
function CaseRow({ c, on, focusId, color, weight, setFocusId, bands, positions }) {
  const words = c.card?.word_count;
  const isCase = c.doc_type === "case";
  const oldLaw = oldLawOf(c);
  const level = isCase && c.court_level && c.court_level !== "unknown" ? LEVEL[c.court_level] : null;
  return (
    <li className={`${on ? "open" : ""} ${c.band === "weak" ? "weak" : ""}`}>
      <button type="button" className="case-row" role="row" aria-expanded={on} onClick={() => setFocusId(c.evidence_ids[0])}>
        <span className="case-rel" role="cell" title="Relevance: the score of this case's best passage (0 to 1)">
          {c.relevance != null ? (
            <>
              <span className="mono">{c.relevance.toFixed(2)}</span>
              <span className={`rel-bar band-${c.band || "none"}`}><i style={{ width: `${Math.round(c.relevance * 100)}%` }} /></span>
            </>
          ) : <span className="muted">n/a</span>}
        </span>
        <span className="case-name" role="cell">
          <span className="case-title">
            <i className="dot big" style={{ background: color }} />
            <span className="wrap-any">{c.case_name || c.citation}</span>
          </span>
          <span className="case-sub">
            <span className="mono small muted wrap-any">{isCase ? c.citation : `Statute ${c.citation || ""}`.trim()}</span>
            <span className={`weight w-${weight.key}`} title={weight.note}>{weight.label}</span>
            {oldLaw && <span className="weight w-old" title={`The ${oldLaw.now} replaced the ${oldLaw.name} in ${oldLaw.since}`}>Older law</span>}
          </span>
        </span>
        <span className="case-court" role="cell">
          <span className="mono wrap-any" title={courtOrPlace(c)}>{c.court_abbrev || c.court || "n/a"}</span>
          {level && <span className="small muted wrap-any">{level}</span>}
        </span>
        <span className="mono" role="cell">{c.year || ""}</span>
        <span className="case-len" role="cell" title={words ? `${words.toLocaleString()} words` : undefined}>
          {words ? (
            <>
              <span className="mono small">{shortCount(words)}</span>
              <span className="len-bar"><i style={{ width: `${Math.max(4, lengthPos(words) * 100)}%` }} /></span>
            </>
          ) : null}
        </span>
        <span className="case-outcome" role="cell">{c.outcome && <OutcomeChip outcome={c.outcome} compact />}</span>
        <span className="case-where" role="cell">
          {positions.length ? <MatchPositions positions={positions} bands={bands} />
            : <span className="mono small muted">{c.evidence_ids.length} {c.evidence_ids.length === 1 ? "passage" : "passages"}</span>}
        </span>
      </button>
      {on && c.evidence_ids.length > 1 && (
        <div className="ev-chips" role="group" aria-label="Passages in this document">
          {c.evidence_ids.map((id) => (
            <button key={id} type="button" className={`ev ${id === focusId ? "on" : ""}`} aria-pressed={id === focusId}
              onClick={() => setFocusId(id)}>
              {id}
            </button>
          ))}
        </div>
      )}
    </li>
  );
}
