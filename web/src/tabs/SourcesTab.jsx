// Sources: every retrieved case and law, beside a reader with the full text.
//
//   top     how many, legend, filters (the less common ones behind "More filters")
//   left    the list: name, court, year and a bar for how well it matches
//   right   CaseReader: the open document at the passage that matched
//
// Filters live on the run (run.filter, run.colorBy) so the Case Hub
// shares them.  Relevance = best passage score; bands are the question's own
// (lib/cases.js).  Old demos without cards or bands still render.
import { useRef, useState } from "react";
import CaseReader from "../components/CaseReader.jsx";
import FilterBar from "../components/FilterBar.jsx";
import Legend from "../components/Legend.jsx";
import { Pending, Segmented } from "../components/primitives.jsx";
import { caseColor, colorLegend, courtOrPlace, filterCases, hasOutcomes, runBands, runCases } from "../lib/cases.js";
import { citationLinks } from "../lib/profile.js";
import { runPassages } from "../lib/stats.js";

const MORE = ["weight", "outcome", "doc_type", "self_rep"];
const ORDER = [{ value: "relevance", label: "Best match" }, { value: "year", label: "Newest" }];
// Descending; ties keep the server's order.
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

  if (!passages.length) return <section className="band"><Pending label="Finding sources…" /></section>;

  const bands = runBands(run);
  const outcomes = hasOutcomes(cases);
  const by = outcomes ? colorBy : "jurisdiction";
  const opts = { province, provinceLabel };
  const shown = filterCases(cases, filter, opts).slice().sort(SORT[order]);
  const focus = passages.find((p) => p.evidence_id === focusId) || passages.find((p) => p.doc_id === shown[0]?.doc_id) || passages[0];
  const focusCase = cases.find((c) => c.doc_id === focus?.doc_id);
  const colorFor = (c) => caseColor(c, by, province);
  const openCase = (c) => setFocusId(c.evidence_ids[0]);
  const firstWeak = order === "relevance" ? shown.findIndex((c) => c.band === "weak") : -1;
  const backToList = () => {
    const row = listRef.current?.querySelector(".rowlink.on");
    (row || listRef.current)?.scrollIntoView({ block: row ? "center" : "start" });
    row?.focus({ preventScroll: true });
  };

  return (
    <div className="sources">
      <div className="src-top">
        <div className="hub-head">
          <h1><b className="disp h-xl">{shown.length}</b> {shown.length < cases.length ? `of ${cases.length} sources` : `source${cases.length === 1 ? "" : "s"}`}</h1>
          <Legend items={[
            ...colorLegend(cases, by, opts).map((l) => ({ ...l, mark: "swatch" })),
            { label: "Case" },
            cases.some((c) => c.doc_type === "statute") && { label: "Law", mark: "law" },
          ]} />
        </div>
        <FilterBar filter={filter} onFilter={setFilter} cases={cases} more={MORE.filter((k) => k !== "outcome" || outcomes)}
          province={province} provinceLabel={provinceLabel} colorBy={by} onColorBy={outcomes ? setColorBy : null} />
      </div>
      <section className="src-list" ref={listRef} aria-label="Sources">
        <Segmented label="Sort by" options={ORDER} value={order} onChange={setOrder} />
        {shown.length === 0 ? (
          <p>No source has all of these. <button type="button" className="link" onClick={() => setFilter({})}>Clear the filters</button></p>
        ) : (
          <ul className="rows">
            {shown.map((c, i) => (
              <li key={c.doc_id}>
                {i === firstWeak && <p className="lbl src-weak">Weaker matches</p>}
                <SourceRow c={c} on={focus?.doc_id === c.doc_id} color={colorFor(c)} onOpen={() => openCase(c)} />
              </li>
            ))}
          </ul>
        )}
      </section>
      <CaseReader focus={focus} caseInfo={focusCase} bands={bands} province={province}
        question={run.query?.reformulated || run.question} cases={cases}
        passages={passages.filter((p) => p.doc_id === focus?.doc_id)}
        links={citationLinks(cases)} colorFor={colorFor} onOpenCase={openCase} onPassage={setFocusId} jump={jump} onBack={backToList}
        hidden={focusCase != null && !shown.includes(focusCase)} onClearFilters={() => setFilter({})}
        isKept={isKept} onKeep={onKeep} />
    </div>
  );
}

function SourceRow({ c, on, color, onOpen }) {
  const isLaw = c.doc_type === "statute";
  return (
    <button type="button" className={`rowlink ${on ? "on" : ""}`} aria-current={on || undefined} onClick={onOpen}>
      <i className={`dot big ${isLaw ? "sq" : ""}`} style={{ background: color }} />
      <span className="row-text">
        <b>{c.case_name || c.citation}</b>
        <span className="muted">{[isLaw ? "Law" : courtOrPlace(c), c.year].filter(Boolean).join(", ")}</span>
        {c.relevance != null && (
          <span className="rel-bar" title={`Match ${c.relevance.toFixed(2)} out of 1`}>
            <i style={{ width: `${Math.max(2, Math.round(c.relevance * 100))}%`, background: color }} />
          </span>
        )}
      </span>
    </button>
  );
}
