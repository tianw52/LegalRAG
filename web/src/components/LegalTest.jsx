import { useMemo } from "react";
import { answerOf, answerPatch, answersOf, factOf, testPath, testTree } from "../lib/legalTest.js";
import { cleanDetail, cleanLabel, goTo, numbered, sourcesOf } from "../lib/outline.js";
import { layoutTree } from "../lib/tree.js";
import Legend from "./Legend.jsx";
import SourceRows from "./SourceRows.jsx";
import Terms from "./Terms.jsx";
import TreeDiagram from "./TreeDiagram.jsx";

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
const classOf = (test, node) => [
  isQuestion(node) ? "round" : "", test.reached.has(node.item.id) ? "" : "off", node === test.end ? "here" : "",
].filter(Boolean).join(" ");

// The tree, top down: a question, then its answers side by side.
export function LegalTestTree({ test, selected, onSelect }) {
  const layout = useMemo(() => layoutTree(test.roots), [test.roots]);
  const { places } = useMemo(() => numbered(test.roots), [test.roots]);
  return (
    <TreeDiagram label={test.view.title} layout={layout} selected={selected} onSelect={onSelect}
      lit={(c) => test.reached.has(c.node.item.id) && test.reached.has(c.from.node.item.id)}
      classOf={(node) => classOf(test, node)}
      textOf={(node) => {
        const to = goTo(node.item, places);
        return to?.only ? `Go to: ${to.label}` : cleanLabel(node.item.label);
      }} />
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
  const { cells, width, rows } = useMemo(() => layoutTree(test.roots), [test.roots]);
  const [cw, rh, w, h] = [84, 54, 66, 26];
  const x = (c) => c.x * cw + w / 2 + 2;
  const y = (c) => c.row * rh + h / 2 + 2;
  const lit = (c) => test.reached.has(c.node.item.id) && test.reached.has(c.from.node.item.id);
  return (
    <svg className="lt-mini" viewBox={`0 0 ${(width - 1) * cw + w + 4} ${(rows - 1) * rh + h + 4}`} aria-hidden="true">
      {cells.filter((c) => c.from).sort((a, b) => lit(a) - lit(b)).map((c) => (
        <path key={c.node.item.id} d={`M${x(c.from)} ${y(c.from)}V${y(c) - rh / 2}H${x(c)}V${y(c)}`} className={lit(c) ? "lit" : ""} />
      ))}
      {cells.map((c) => (
        <rect key={c.node.item.id} x={x(c) - w / 2} y={y(c) - h / 2} width={w} height={h} rx={isQuestion(c.node) ? h / 2 : 0}
          className={classOf(test, c.node)} />
      ))}
    </svg>
  );
}

export const TestLegend = ({ selected }) => (
  <Legend items={[...TEST_KEY, selected && { label: "Selected", mark: "box ring" }]} />
);
