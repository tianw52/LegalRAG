import { useMemo, useState } from "react";
import HubChart from "../components/HubChart.jsx";
import ViewBody from "../components/ViewBody.jsx";
import { LegalTestTree, TestLegend, useLegalTest } from "../components/LegalTest.jsx";
import Legend from "../components/Legend.jsx";
import { boardItems, boardText } from "../lib/board.js";
import { caseColor, colorLegend, courtOrPlace, facetLabel, filterCases, outcomeLabel } from "../lib/cases.js";
import { excerpt } from "../lib/excerpt.js";
import { evidenceIndex } from "../lib/exploration.js";
import { runFacts } from "../lib/facts.js";
import { CHARTS, chartText } from "../lib/hub.js";

const TRY = ["Chart the cases by court", "Compare the top 3 cases", "Chart the outcomes by decade"];
const QUOTE = 420;

// My board: the charts, quotes and cases kept from this exploration, to copy or print.
export default function BoardTab(props) {
  const { run, province, provinceLabel, onAsk, onKeep, updateRun } = props;
  const [undo, setUndo] = useState(null); // the board before the last Remove
  const [said, setSaid] = useState("");
  const items = boardItems(run);
  const opts = { province, provinceLabel };
  const remove = (b) => {
    setSaid("");
    setUndo(run.board);
    onKeep(b);
  };
  const putBack = () => {
    updateRun((r) => ({ ...r, board: undo }));
    setUndo(null);
  };
  const copy = () => navigator.clipboard.writeText(boardText(run, (b) => chartText(b, opts)))
    .then(() => setSaid("Copied. Paste it into an email or a document."), () => setSaid("Couldn't copy"));

  return (
    <div className="board">
      <header className="page-head">
        <h1 className="disp h-xl">My board</h1>
        <span role="status" className="muted">{said || (undo && "Removed.")}</span>
        {undo && !said && <button type="button" className="link" onClick={putBack}>Undo</button>}
        <button type="button" className="pill" disabled={!items.length} onClick={copy}>Copy to share</button>
        <button type="button" className="pill" disabled={!items.length} onClick={() => window.print()}>Print</button>
      </header>
      {items.length ? (
        <>
          <p className="print-only"><b>{run.question}</b></p>
          <div className="board-grid">
            {items.map((b) => (
              <BoardCard key={`${b.type}:${b.ref}`} {...props} b={b} onRemove={() => remove(b)} />
            ))}
          </div>
          <p className="print-only">General information, not legal advice.</p>
        </>
      ) : (
        <div className="board-empty">
          <p className="big">Keep charts, quotes and cases here.</p>
          <p>Press Keep on anything in this exploration, or ask the chat for a chart, such as:</p>
          <ul>{TRY.map((t) => <li key={t}>{t}</li>)}</ul>
          <button type="button" className="btn primary" onClick={onAsk}>Ask for a chart</button>
        </div>
      )}
    </div>
  );
}

function BoardCard({ b, run, province, provinceLabel, openEvidence, onEnlarge, onRemove }) {
  const evidenceById = useMemo(() => evidenceIndex(run), [run.evidence]); // eslint-disable-line react-hooks/exhaustive-deps
  const opts = { province, provinceLabel };
  let title;
  let from;
  let body;
  let wide = false;
  let open = null;
  if (b.view) {
    title = b.view.title;
    from = b.view.source === "chat" ? "Made in the chat" : "Kept from the facts page";
    open = { label: "Enlarge", go: () => onEnlarge(b.ref) };
    wide = !b.view.spec?.bars;
    body = b.view.kind === "legal_test" && b.view.source !== "chat" ? <KeptTest run={run} /> : <ViewBody view={b.view} evidenceById={evidenceById} onOpen={openEvidence} />;
  } else if (b.passage) {
    const p = b.passage;
    title = p.case_name || p.citation;
    from = "Kept from Sources";
    open = { label: "Read", go: () => openEvidence(b.ref) };
    body = (
      <>
        <blockquote style={{ borderColor: caseColor(p, "jurisdiction", province) }}>{excerpt(p.text, QUOTE)}</blockquote>
        <p className="muted">{[p.court, p.year, p.citation !== title && p.citation].filter(Boolean).join(", ")}</p>
      </>
    );
  } else if (b.doc) {
    const d = b.doc;
    const first = evidenceById[d.evidence_ids?.[0]];
    title = d.case_name || d.citation;
    from = d.doc_type === "statute" ? "A law you kept" : "A case you kept";
    open = first && { label: "Read", go: () => openEvidence(first.evidence_id) };
    body = (
      <>
        <p>{[d.doc_type === "statute" ? "Law" : courtOrPlace(d), d.year, d.citation !== title && d.citation].filter(Boolean).join(", ")}</p>
        {d.outcome && <p><span className="muted">Outcome</span> <b>{outcomeLabel(d.outcome)}</b></p>}
      </>
    );
  } else {
    const filter = b.filter || {};
    const cases = filterCases(b.cases, filter, opts);
    const on = Object.entries(filter).map(([k, v]) => facetLabel(k, v, provinceLabel));
    const colors = b.ref === "year" || b.ref === "jurisdiction";
    title = CHARTS[b.ref].title;
    from = "Kept from Case Hub";
    body = (
      <>
        {on.length > 0 && <p className="muted">Only: {on.join(", ")}</p>}
        <HubChart chart={b.ref} all={b.cases} cases={cases} filter={filter} {...opts} height={240} colorFor={(c) => caseColor(c, "jurisdiction", province)} />
        {colors && (
          <Legend items={[
            ...colorLegend(cases, "jurisdiction", opts).map((l) => ({ ...l, mark: "swatch" })),
            ...(b.ref === "year" ? [{ label: "Case" }, { label: "Law", mark: "law" }] : []),
          ]} />
        )}
      </>
    );
  }
  return (
    <section className={`board-card ${wide ? "wide" : ""}`} aria-label={title}>
      <header>
        <h2 className="h-sub">{title}</h2>
        {open && <button type="button" className="link" onClick={open.go}>{open.label}</button>}
        <button type="button" className="link" onClick={onRemove}>Remove</button>
      </header>
      {body}
      <span className="small muted board-from">{from}</span>
    </section>
  );
}

function KeptTest({ run }) {
  const test = useLegalTest(run, runFacts(run));
  if (!test) return null;
  return (
    <>
      <p><span className="muted">{test.where.lead}</span> <b>{test.where.label}</b></p>
      <LegalTestTree test={test} onSelect={() => {}} />
      <TestLegend />
    </>
  );
}
