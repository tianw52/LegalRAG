import { useMemo, useState } from "react";
import PlaceMap from "../components/charts/PlaceMap.jsx";
import { FactDot, FactLegend } from "../components/FactRows.jsx";
import KeepButton from "../components/KeepButton.jsx";
import { LegalTestMini, TestLegend, useLegalTest } from "../components/LegalTest.jsx";
import Legend from "../components/Legend.jsx";
import SearchProgress from "../components/SearchProgress.jsx";
import Terms from "../components/Terms.jsx";
import { Skeleton } from "../components/primitives.jsx";
import { caseColor, colorLegend, courtOrPlace, outcomeLabel, runCases } from "../lib/cases.js";
import { excerpt } from "../lib/excerpt.js";
import { evidenceIndex } from "../lib/exploration.js";
import { FACT_ANSWERS, factState, openFacts, runFacts } from "../lib/facts.js";
import { GROUP_COLOR, GROUP_LABEL, jurisdictionGroup } from "../lib/jurisdiction.js";
import { lawyerPrep, lawyerText, legalAid } from "../lib/lawyer.js";
import { missedNearby } from "../lib/nearby.js";
import { useNearQuestion } from "../lib/useNearQuestion.js";

const QUICK = 3;

// Overview: the short answer, the sources by match with one of them open, quick questions,
// what could change the answer, and the ways on.  While the search runs it shows its progress.
export default function OverviewTab(props) {
  const { run, progress, setTab, province, provinceLabel, coverage } = props;
  const cases = useMemo(() => runCases(run), [run.views]); // eslint-disable-line react-hooks/exhaustive-deps
  const facts = useMemo(() => runFacts(run), [run.views, run.evidence]); // eslint-disable-line react-hooks/exhaustive-deps
  const [picked, setPicked] = useState(null);

  if (!run.done && !run.plan && !run.viewErrors.plan) return <SearchProgress run={run} progress={progress} onOpen={setTab} />;

  const ranked = cases.slice().sort((a, b) => (b.relevance ?? 0) - (a.relevance ?? 0));
  const current = ranked.find((c) => c.doc_id === picked) || ranked[0];
  return (
    <>
      <div className="over">
        <div className="over-main">
          <section className="gist">
            <h1 className="disp h-xl">{run.plan?.topic || "Your sources"}</h1>
            {run.plan ? <p><Terms text={run.plan.orientation} /></p> : <p className="muted">There is no summary for this search. The sources below still answer it.</p>}
            {coverage && <p className="coverage">{coverage}</p>}
          </section>
          {ranked.length > 0 ? (
            <>
              <SourceBars {...{ ranked, current, province, provinceLabel, setTab }} onPick={(c) => setPicked(c.doc_id)} />
              <SourceCard {...props} c={current} />
            </>
          ) : <p>No sources were found. Try all of Canada, or put the question another way.</p>}
        </div>
        <aside className="over-side">
          <QuickQuestions {...props} facts={facts} />
          {ranked.length > 0 && (
            <section>
              <h2 className="h-sub">Jurisdiction</h2>
              <button type="button" className="map-card-btn" onClick={() => setTab("hub", { big: "jurisdiction" })}>
                <PlaceMap cases={ranked} province={province} zoom={2.2} />
                <Legend items={colorLegend(ranked, "jurisdiction", { province, provinceLabel })}><span className="as-link">Open map</span></Legend>
              </button>
            </section>
          )}
          <Outside {...props} cases={cases} />
        </aside>
      </div>
      <CouldChange {...props} facts={facts} />
      <KeepExploring {...props} cases={ranked} />
      <NextSteps {...props} />
    </>
  );
}

function SourceBars({ ranked, current, province, provinceLabel, onPick, setTab }) {
  const best = Math.max(0.01, ranked[0].relevance ?? 1);
  return (
    <section>
      <div className="sec-head">
        <h2 className="h-sub">{ranked.length} source{ranked.length === 1 ? "" : "s"}, best match first</h2>
        <button type="button" className="link" onClick={() => setTab("sources")}>See all sources</button>
      </div>
      <div className="bars" role="group" aria-label="Sources, best match first">
        {ranked.map((c) => (
          <button key={c.doc_id} type="button" className={`bar ${c === current ? "on" : ""}`} aria-pressed={c === current}
            title={`${c.case_name || c.citation}${c.year ? `, ${c.year}` : ""}`} aria-label={`${c.case_name || c.citation}, ${courtOrPlace(c) || ""} ${c.year || ""}`}
            style={{ height: `${Math.max(6, ((c.relevance ?? best) / best) * 100)}%`, background: caseColor(c, "jurisdiction", province) }} onClick={() => onPick(c)} />
        ))}
      </div>
      <div className="bars-foot">
        <span className="muted">Best match</span>
        <Legend items={colorLegend(ranked, "jurisdiction", { province, provinceLabel }).map((l) => ({ ...l, mark: "bar" }))} />
        <span className="muted">Weakest</span>
      </div>
    </section>
  );
}

function SourceCard({ run, c, province, openEvidence, setTab, onLook, onAsk, isKept, onKeep }) {
  const byId = evidenceIndex(run);
  const first = byId[c.evidence_ids[0]];
  const isLaw = c.doc_type === "statute";
  const outcome = !isLaw && outcomeLabel(c.outcome);
  return (
    <article className="source-card" aria-live="polite">
      <header>
        <h3>{c.case_name || c.citation}</h3>
        <span className="muted">{[isLaw ? "Law" : courtOrPlace(c), c.year].filter(Boolean).join(", ")}</span>
        {outcome && <span className="source-outcome"><span className="muted">Outcome</span> <b>{outcome}</b></span>}
      </header>
      {first && <blockquote style={{ borderColor: caseColor(c, "jurisdiction", province) }}>{excerpt(first.text)}</blockquote>}
      <footer>
        <button type="button" className="pill" onClick={() => openEvidence(c.evidence_ids[0])}>Read</button>
        <KeepButton item={{ type: "case", ref: c.doc_id }} isKept={isKept} onKeep={onKeep} />
        <button type="button" className="link" onClick={() => setTab("map", { doc: c.doc_id })}>Find similar cases</button>
        <button type="button" className="link" onClick={() => { onLook(c.case_name || c.citation, c.evidence_ids[0]); onAsk(); }}>Ask about it</button>
      </footer>
    </article>
  );
}

// The facts that matter most, one at a time.  The set is fixed when the facts arrive, so
// answering one moves on to the next.
function QuickQuestions({ run, facts, setAnswer, setTab }) {
  const failed = run.viewErrors.fact_toggle;
  const ids = useMemo(() => openFacts(facts).slice(0, QUICK).map((f) => f.id), [facts]);
  const [skipped, setSkipped] = useState([]);
  const left = ids.filter((id) => !run.answers[id] && !skipped.includes(id));
  const fact = facts.find((f) => f.id === left[0]);
  if (!facts.length && (failed || run.done)) return null;
  return (
    <section>
      <div className="sec-head">
        <h2 className="h-sub">{ids.length ? `${ids.length} quick question${ids.length === 1 ? "" : "s"}` : "Quick questions"}</h2>
        {fact && ids.length > 1 && <span className="muted">{ids.length - left.length + 1} of {ids.length}</span>}
      </div>
      <div className="quick">
        {!facts.length ? <Skeleton widths={[90, 70]} /> : fact ? (
          <>
            <p>Is this true? <b>{fact.text}</b></p>
            <div role="group" aria-label={fact.text} className="toggles">
              {FACT_ANSWERS.map((a) => (
                <button key={a.value} type="button" className="pill" onClick={() => (a.value === "unsure" ? setSkipped([...skipped, fact.id]) : setAnswer(fact.id, a.value))}>{a.label}</button>
              ))}
            </div>
          </>
        ) : <p>{ids.length ? "Thanks. You can change your answers at any time." : "Your question already covers the facts these sources turn on."}</p>}
      </div>
      <button type="button" className="link" onClick={() => setTab("facts")}>All facts and the legal test</button>
    </section>
  );
}

// Cases close to the question that the search did not keep.
function Outside({ run, cases, province, setTab }) {
  const { map, question } = useNearQuestion(run);
  const filtered = Boolean(run.query?.jurisdictions?.length);
  const missed = useMemo(() => missedNearby(question, map?.points || [], cases, { province, filtered, k: 2 }), [question, map, cases, province, filtered]);
  if (!missed.length) return null;
  const groups = [...new Set(missed.map((p) => jurisdictionGroup(p.jurisdiction, province)))];
  return (
    <section>
      <h2 className="h-sub">Similar, not in your sources</h2>
      <ul className="rows">
        {missed.map((p) => (
          <li key={p.doc_id}>
            <button type="button" className="rowlink" onClick={() => setTab("map", { doc: p.doc_id })}>
              <i className="dot big" style={{ background: GROUP_COLOR[jurisdictionGroup(p.jurisdiction, province)] }} />
              <span className="row-text"><b>{p.case_name || p.citation}</b><span className="muted">{[p.court, p.year].filter(Boolean).join(", ")}</span></span>
            </button>
          </li>
        ))}
      </ul>
      <Legend items={groups.map((g) => ({ label: GROUP_LABEL[g], color: GROUP_COLOR[g] }))} />
    </section>
  );
}

function CouldChange({ run, facts, setTab }) {
  const test = useLegalTest(run, facts);
  const waiting = !run.done && !(facts.length && test);
  if (!facts.length && !test && !waiting) return null;
  return (
    <section className="could" aria-labelledby="could-h">
      <div className="sec-head">
        <h2 id="could-h" className="disp h-l">What could change this</h2>
        <button type="button" className="btn primary" disabled={!facts.length && !test} onClick={() => setTab("facts")}>Open facts and legal test</button>
      </div>
      <div className="could-cols">
        <div>
          {facts.length ? (
            <>
              <ul className="rows">
                {facts.map((f) => {
                  const st = factState(f, run.answers);
                  return (
                    <li key={f.id}>
                      <button type="button" className="rowlink" onClick={() => setTab("facts", { fact: f.id })}>
                        <FactDot from={st.from} />
                        <span className="row-text">{f.text}</span>
                        <span className="muted nowrap">{st.text}</span>
                      </button>
                    </li>
                  );
                })}
              </ul>
              <FactLegend facts={facts} answers={run.answers} />
            </>
          ) : waiting && <Skeleton widths={[90, 80, 85, 70]} />}
        </div>
        {test ? (
          <button type="button" className="mini-test" onClick={() => setTab("facts")} aria-label={`${test.view.title}. ${test.where.lead} ${test.where.label}`}>
            <b>{test.view.title}</b>
            <span><span className="muted">{test.where.lead}</span> {test.where.label}</span>
            <LegalTestMini test={test} />
            <TestLegend />
          </button>
        ) : waiting && <div className="mini-test"><Skeleton widths={[60, 80, 50]} /></div>}
      </div>
    </section>
  );
}

function KeepExploring({ run, cases, province, setTab, progress }) {
  const board = run.board?.length || 0;
  const tiles = [
    { id: "map", title: "Similar cases", note: "Cases close to yours, even ones your search left out.", art: <NearbyArt /> },
    { id: "hub", title: "Case Hub", note: "Your sources by year, jurisdiction, court and outcome.", art: <DecadeArt cases={cases} province={province} /> },
    { id: "board", title: "My board", note: board ? `${board} thing${board === 1 ? "" : "s"} kept.` : "Keep charts, quotes and cases to share or print.", art: <BoardArt /> },
  ];
  return (
    <section className="more">
      <h2 className="disp h-l">Keep exploring</h2>
      <div className="more-tiles">
        {tiles.map((t) => (
          <button key={t.id} type="button" className="more-tile" disabled={!progress.ready[t.id]} onClick={() => setTab(t.id)}>
            {t.art}
            <b>{t.title}</b>
            <span>{t.note}</span>
          </button>
        ))}
      </div>
    </section>
  );
}

function NextSteps({ run, province, onExplore }) {
  const [copied, setCopied] = useState("");
  const asks = run.plan?.follow_up_questions || [];
  const { questions, facts } = lawyerPrep(run);
  const aid = legalAid(province);
  if (!asks.length && !questions.length) return null;
  const copy = () => navigator.clipboard.writeText(lawyerText(run))
    .then(() => setCopied("Copied"), () => setCopied("Couldn't copy"));
  return (
    <section className="next">
      {asks.length > 0 && (
        <div>
          <h2 className="h-sub">You might also ask</h2>
          <ul className="rows">
            {asks.map((q) => (
              <li key={q}><button type="button" className="rowlink follow" onClick={() => onExplore(q)}><span className="row-text">{q}</span></button></li>
            ))}
          </ul>
        </div>
      )}
      {questions.length > 0 && (
        <details className="lawyer">
          <summary className="h-sub">Before you see a lawyer</summary>
          <h3>Questions to ask</h3>
          <ul>{questions.map((q) => <li key={q}><Terms text={q} /></li>)}</ul>
          {facts.length > 0 && (
            <>
              <h3>Be ready to say if each of these is true</h3>
              <ul>{facts.map((f) => <li key={f.id}><Terms text={f.text} /></li>)}</ul>
            </>
          )}
          <p>
            <button type="button" className="pill" onClick={copy}>Copy this list</button> <span role="status">{copied}</span>
          </p>
          {aid && <p>If you can't afford a lawyer, start with <a href={aid.url} target="_blank" rel="noreferrer">{aid.name} ↗</a>.</p>}
        </details>
      )}
    </section>
  );
}

function NearbyArt() {
  const rest = [[12, 40], [34, 16], [58, 50], [80, 26], [104, 12], [150, 44], [176, 18], [196, 50], [222, 28], [246, 12], [270, 42], [288, 22]];
  return (
    <svg viewBox="0 0 300 62" aria-hidden="true">
      {rest.map(([x, y]) => <circle key={x} cx={x} cy={y} r="5" fill="#B3B1A7" />)}
      {[[122, 22, "local"], [136, 46, "federal"], [160, 20, "federal"]].map(([x, y, g]) => <circle key={x} cx={x} cy={y} r="8" fill={GROUP_COLOR[g]} />)}
      <path d="M142 22l9 9l-9 9l-9 -9z" fill="var(--ink)" />
    </svg>
  );
}

function DecadeArt({ cases, province }) {
  const by = {};
  cases.filter((c) => c.year).forEach((c) => (by[Math.floor(c.year / 10)] ||= []).push(c));
  const cols = Object.keys(by).sort().slice(-9);
  return (
    <svg viewBox="0 0 300 62" aria-hidden="true">
      {cols.map((d, i) => by[d].slice(0, 5).map((c, k) => (
        <circle key={c.doc_id} cx={12 + (i * 276) / Math.max(1, cols.length - 1)} cy={56 - k * 12} r="5" fill={caseColor(c, "jurisdiction", province)} />
      )))}
    </svg>
  );
}

function BoardArt() {
  return (
    <svg viewBox="0 0 300 62" aria-hidden="true">
      {[0, 102, 204].map((x) => <rect key={x} x={x + 1} y="1" width="92" height="60" fill="var(--white)" stroke="var(--line-strong)" />)}
      {[[14, 34], [30, 20], [46, 42], [62, 12]].map(([x, h]) => <rect key={x} x={x} y={54 - h} width="11" height={h} fill="var(--ink)" />)}
      {[14, 26, 38].map((y, i) => <rect key={y} x="118" y={y} width={[62, 54, 34][i]} height="5" fill="var(--weak)" />)}
      <circle cx="232" cy="26" r="9" fill="var(--federal)" /><circle cx="264" cy="40" r="6" fill="var(--local)" />
    </svg>
  );
}
