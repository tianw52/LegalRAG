import { useMemo } from "react";
import { answerOf, answerPatch, answersOf, factOf, layoutTest, testPath, testTree } from "../lib/legalTest.js";
import { cleanDetail, cleanLabel, goTo, numbered, sourcesOf } from "../lib/outline.js";
import Legend from "./Legend.jsx";
import SourceRows from "./SourceRows.jsx";
import Terms from "./Terms.jsx";

export const TEST_KEY = [
  { label: "Question", mark: "round" },
  { label: "Conclusion", mark: "box" },
  { label: "Where your answers lead", mark: "box here" },
  { label: "Not reached", mark: "box off" },
];

// The legal test of a run and where the current answers lead.
export function useLegalTest(run, facts) {
  const view = useMemo(() => run.viewOrder.map((id) => run.views[id]).find((v) => v.kind === "legal_test" && v.source !== "chat"), [run.views, run.viewOrder]);
  const roots = useMemo(() => testTree(view?.spec), [view]);
  const state = { facts, answers: run.answers, testAnswers: run.testAnswers };
  if (!roots.length) return null;
  const { reached, end } = testPath(roots, state);
  const label = cleanLabel(end.item.label);
  return { view, roots, state, reached, end, where: end.children.length ? { lead: "Next question:", label } : { lead: "With these answers:", label } };
}

const isQuestion = (node) => node.children.length > 0;
const classOf = (test, node, selected) => [
  "lt-node", isQuestion(node) ? "round" : "", test.reached.has(node.item.id) ? "" : "off",
  node === test.end ? "here" : "", selected === node.item.id ? "on" : "",
].filter(Boolean).join(" ");

// The tree: the next question is below, conclusions and other branches to the right.
export function LegalTestTree({ test, selected, onSelect }) {
  const { cells, cols, rows } = useMemo(() => layoutTest(test.roots), [test.roots]);
  const { places } = useMemo(() => numbered(test.roots), [test.roots]);
  const lit = (c) => c.from && test.reached.has(c.node.item.id) && test.reached.has(c.from.node.item.id);
  const lines = cells.filter((c) => c.from).sort((a, b) => lit(a) - lit(b));
  return (
    <div className="lt-scroll" tabIndex={0} role="group" aria-label={test.view.title}>
      <div className="lt" style={{ gridTemplateColumns: `repeat(${cols}, minmax(168px, 220px))`, gridTemplateRows: `repeat(${rows}, auto)` }}>
        {lines.map((c) => (
          <i key={`l${c.node.item.id}`} aria-hidden="true" className={`lt-line ${c.row > c.from.row ? "down" : "side"} ${lit(c) ? "lit" : ""}`}
            style={c.row > c.from.row ? { gridColumn: c.col + 1, gridRow: c.from.row + 1 } : { gridColumn: `${c.from.col + 1} / ${c.col + 1}`, gridRow: c.row + 1 }}>
            {c.node.answer && <span>{c.node.answer}</span>}
          </i>
        ))}
        {cells.map(({ node, col, row }) => {
          const to = goTo(node.item, places);
          return (
            <button key={node.item.id} type="button" className={classOf(test, node, selected)} aria-pressed={selected === node.item.id}
              style={{ gridColumn: col + 1, gridRow: row + 1 }} onClick={() => onSelect(node)}>
              {to?.only ? `Go to: ${to.label}` : cleanLabel(node.item.label)}
            </button>
          );
        })}
      </div>
    </div>
  );
}

// The chosen step: its text, its answer, the sources behind it.
export function LegalTestStep({ test, node, evidenceById, onAnswer, onAsk, onOpen }) {
  const answer = isQuestion(node) ? answerOf(node, test.state) : null;
  const options = answersOf(node);
  const text = cleanDetail(node.item.detail, evidenceById);
  const pick = (value) => onAnswer(answerPatch(node, value === answer ? null : value, test.state.facts), node, value === answer ? null : value);
  return (
    <section className="lt-step" aria-live="polite">
      <div className="lt-step-text">
        <h3 className="h-sub">{cleanLabel(node.item.label)}</h3>
        {text && <p><Terms text={text} /></p>}
        <SourceRows sources={sourcesOf(node.item.evidence_ids, evidenceById).slice(0, 3)} onOpen={onOpen} />
      </div>
      <div className="lt-step-act">
        {options.length > 0 && (
          <div role="group" aria-label={cleanLabel(node.item.label)} className="toggles">
            {options.map((o) => (
              <button key={o} type="button" className={`pill ${answer === o ? "on" : ""}`} aria-pressed={answer === o} onClick={() => pick(o)}>{o}</button>
            ))}
          </div>
        )}
        {factOf(node, test.state.facts) && <span className="small muted">Also answers a fact on the left</span>}
        <button type="button" className="link" onClick={() => onAsk(node)}>Ask about this</button>
      </div>
    </section>
  );
}

// The same tree without words, for the Overview.
export function LegalTestMini({ test }) {
  const { cells, cols, rows } = useMemo(() => layoutTest(test.roots), [test.roots]);
  const [cw, rh, w, h] = [92, 52, 64, 24];
  const x = (c) => c.col * cw + w / 2 + 2;
  const y = (c) => c.row * rh + h / 2 + 2;
  return (
    <svg className="lt-mini" viewBox={`0 0 ${(cols - 1) * cw + w + 4} ${(rows - 1) * rh + h + 4}`} aria-hidden="true">
      {cells.filter((c) => c.from).map((c) => (
        <line key={c.node.item.id} x1={x(c.from)} y1={y(c.from)} x2={x(c)} y2={y(c)}
          className={test.reached.has(c.node.item.id) && test.reached.has(c.from.node.item.id) ? "lit" : ""} />
      ))}
      {cells.map((c) => (
        <rect key={c.node.item.id} x={x(c) - w / 2} y={y(c) - h / 2} width={w} height={h} rx={isQuestion(c.node) ? 10 : 0}
          className={classOf(test, c.node)} />
      ))}
    </svg>
  );
}

export const TestLegend = ({ selected }) => (
  <Legend items={[...TEST_KEY, selected && { label: "Selected", mark: "box ring" }]} />
);
