import { useMemo, useState } from "react";
import DemoViz from "../components/DemoViz.jsx";
import { FactDot, FactLegend } from "../components/FactRows.jsx";
import KeepButton from "../components/KeepButton.jsx";
import { LegalTestStep, LegalTestTree, TestLegend, useLegalTest } from "../components/LegalTest.jsx";
import PaneDivider from "../components/PaneDivider.jsx";
import SourceRows from "../components/SourceRows.jsx";
import { Pending, SourceLinks } from "../components/primitives.jsx";
import Terms from "../components/Terms.jsx";
import { evidenceIndex } from "../lib/exploration.js";
import { FACT_ANSWERS, factState, runFacts } from "../lib/facts.js";
import { factOf } from "../lib/legalTest.js";
import { cleanDetail, cleanLabel, isOutline, sourcesOf } from "../lib/outline.js";
import { useKept } from "../lib/useKept.js";

// Facts and legal test on one page, opened from the Overview.  A fact and the question of the
// test that asks about it share one answer.
export default function FactsPage(props) {
  const { run, setTab, nav } = props;
  const facts = useMemo(() => runFacts(run), [run.views, run.evidence]); // eslint-disable-line react-hooks/exhaustive-deps
  const [openFact, setOpenFact] = useState(nav.fact || null);
  return (
    <div className="facts-page">
      <header className="page-head">
        <button type="button" className="pill" onClick={() => setTab("overview")}>← Overview</button>
        <h1 className="disp h-xl">What could change the answer</h1>
      </header>
      <div className="facts-cols">
        <FactList {...props} facts={facts} openFact={openFact} setOpenFact={setOpenFact} />
        <PaneDivider id="facts" label="Resize the facts and the legal test" sized="prev" min={320} minOther={400} stackBelow={1000} />
        <Views {...props} facts={facts} openFact={openFact} setOpenFact={setOpenFact} />
      </div>
    </div>
  );
}

function FactList({ run, facts, setAnswer, updateRun, openFact, setOpenFact, openEvidence, onLook }) {
  const [undo, setUndo] = useState(null); // the answers before the last Reset
  const failed = run.viewErrors.fact_toggle;
  const open = facts.filter((f) => factState(f, run.answers).value === "unsure").length;
  const changed = Object.values(run.answers).some(Boolean) || Object.values(run.testAnswers || {}).some(Boolean);
  return (
    <section className="fact-list" aria-labelledby="facts-h">
      <div className="sec-head">
        <h2 id="facts-h" className="h-sub">{facts.length ? `${facts.length} facts` : "Facts"}</h2>
        {facts.length > 0 && <span className="muted">{open ? `${open} not sure` : "All answered"}</span>}
        {changed && (
          <button type="button" className="link" onClick={() => {
            setUndo({ answers: run.answers, testAnswers: run.testAnswers });
            updateRun((r) => ({ ...r, answers: {}, testAnswers: {} }));
          }}>Reset</button>
        )}
        {!changed && undo && <button type="button" className="link" onClick={() => updateRun((r) => ({ ...r, ...undo }))}>Undo reset</button>}
      </div>
      {!facts.length ? (
        failed ? <p className="error">The facts could not be built: {failed}</p>
          : run.done ? <p>These sources do not turn on particular facts.</p> : <Pending label="Working out which facts matter…" />
      ) : (
        <>
          <ol className="rows">
            {facts.map((f) => {
              const st = factState(f, run.answers);
              const on = openFact === f.id;
              return (
                <li key={f.id} className={on ? "open" : ""}>
                  <div className="fact-line">
                    <FactDot from={st.from} />
                    <button type="button" className="fact-name" aria-expanded={on} onClick={() => {
                      setOpenFact(on ? null : f.id);
                      if (!on) onLook(f.text);
                    }}>{f.text}</button>
                    <span role="group" aria-label={f.text} className="toggles">
                      {FACT_ANSWERS.map((a) => (
                        <button key={a.value} type="button" className={`pill ${st.value === a.value ? (run.answers[f.id] ? "on" : "guess") : ""}`}
                          aria-pressed={st.value === a.value} onClick={() => setAnswer(f.id, a.value)}>{a.label}</button>
                      ))}
                    </span>
                  </div>
                  {on && (
                    <div className="fact-more">
                      <div className={st.value === "yes" ? "now" : ""}><b>Why it matters</b><p><Terms text={f.why_it_matters} /></p></div>
                      {f.if_changed && <div className={st.value === "no" ? "now" : ""}><b>If no</b><p><Terms text={f.if_changed} /></p></div>}
                      <SourceLinks ids={f.evidence_ids} onOpen={openEvidence} />
                    </div>
                  )}
                </li>
              );
            })}
          </ol>
          <FactLegend facts={facts} answers={run.answers} />
        </>
      )}
    </section>
  );
}

// Right side: the legal test, or another map the planner chose for this question.
function Views(props) {
  const { run, facts, openEvidence, onLook, onAsk, chatOpen, updateRun, setOpenFact, isKept, onKeep } = props;
  const evidenceById = useMemo(() => evidenceIndex(run), [run.evidence]); // eslint-disable-line react-hooks/exhaustive-deps
  const planned = (run.plan?.views || []).map((v, i) => ({ ...v, id: `adhoc_${i}` }))
    .sort((a, b) => (b.kind === "legal_test") - (a.kind === "legal_test"));
  const [current, setCurrent] = useKept(run.plan, "map", null);
  const [step, setStep] = useKept(run.plan, "step", null);
  const [selection, setSelection] = useState(null);
  const test = useLegalTest(run, facts);

  if (!run.plan) return <section className="test-side"><Pending label={run.done ? "No legal test for this question." : "Choosing the right legal test…"} /></section>;
  if (!planned.length) {
    return <section className="test-side"><h2 className="h-sub">Legal test</h2><p>{cleanDetail(run.plan.extra_views_reason, evidenceById) || "No legal test for this question."}</p></section>;
  }

  const active = planned.find((v) => v.id === current) || planned[0];
  const view = run.views[active.id];
  const error = run.viewErrors[active.id];
  const isTest = active.kind === "legal_test" && test;
  const nodes = [];
  const walk = (n) => { nodes.push(n); n.children.forEach(walk); };
  if (isTest) test.roots.forEach(walk);
  const node = isTest && (nodes.find((n) => n.item.id === step) || test.end);
  const look = (n) => {
    setStep(n.item.id);
    onLook(cleanLabel(n.item.label));
    const fact = factOf(n, facts);
    if (fact) setOpenFact(fact.id);
  };
  function answer(patch, at, value) {
    updateRun((r) => ({ ...r, answers: { ...r.answers, ...patch.answers }, testAnswers: { ...r.testAnswers, ...patch.testAnswers } }));
    const next = value && at.children.find((c) => c.answer === value);
    if (next) setStep(next.item.id);
  }

  return (
    <section className="test-side" aria-labelledby="test-h">
      <div className="sec-head">
        <h2 id="test-h" className="h-sub">{active.title}</h2>
        {view && <KeepButton item={{ type: "view", ref: active.id }} isKept={isKept} onKeep={onKeep} />}
      </div>
      {planned.length > 1 && (
        <div className="toggles" role="group" aria-label="Show">
          {planned.map((v) => (
            <button key={v.id} type="button" className={`pill ${v.id === active.id ? "on" : ""}`} aria-pressed={v.id === active.id}
              onClick={() => { setCurrent(v.id); setSelection(null); }}>{VIEW_NAME[v.kind] || "Map"}</button>
          ))}
        </div>
      )}
      {error ? <p className="error">This could not be built: {error}</p> : !view ? <Pending label="Building…" /> : isTest ? (
        <>
          <p aria-live="polite" className="test-where"><span className="muted">{test.where.lead}</span> <b>{test.where.label}</b></p>
          <LegalTestTree test={test} selected={node.item.id} onSelect={look} />
          <LegalTestStep test={test} node={node} evidenceById={evidenceById} onAnswer={answer} onOpen={openEvidence}
            onAsk={(n) => { look(n); onAsk(); }} />
          <TestLegend selected />
        </>
      ) : (
        <>
          {view.spec.type !== "statute_tree" && <p className="muted">{cleanDetail(active.purpose, evidenceById)}</p>}
          <DemoViz spec={view.spec} evidenceById={evidenceById} onOpen={openEvidence} chatOpen={chatOpen}
            onSelect={(s) => { setSelection(s); if (s) onLook(s.label); }} />
          {selection && !isOutline(view.spec) && (
            <div className="view-picked" aria-live="polite">
              <h3 className="h-sub">{selection.label}</h3>
              {selection.detail && <p>{selection.detail}</p>}
              <SourceRows sources={sourcesOf(selection.evidenceIds, evidenceById)} onOpen={openEvidence} />
            </div>
          )}
        </>
      )}
      <p className="small muted">Built by the assistant. Check it against the law itself.</p>
    </section>
  );
}

const VIEW_NAME = {
  legal_test: "Legal test", rule_hierarchy: "Rules", process_flow: "Steps", comparison: "Comparison",
  concept_map: "Concepts", scenario_timeline: "Dates",
};
