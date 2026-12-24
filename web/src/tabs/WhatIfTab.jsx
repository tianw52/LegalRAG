import { Dot, Pending, SourceLinks, Switch, TabHead } from "../components/primitives.jsx";
import { FACT_STATUS, factIsOff, offLabel, runFacts } from "../lib/facts.js";
import Meta from "../components/Meta.jsx";
import Terms from "../components/Terms.jsx";

// Facts that matter (fact_toggle view).  Flip a fact off to see what the
// sources say would change.  Facts the user never mentioned start flipped.
// Flips are stored as answers (run.answers), shared with the Overview.
export default function WhatIfTab({ run, openEvidence, setAnswer, onLook }) {
  const view = run.views.fact_toggle;
  const facts = runFacts(run);
  const topic = run.plan?.topic || "Fact Breakdown";

  if (!view) {
    const failed = run.viewErrors?.fact_toggle;
    return (
      <>
        <TabHead title={topic} />
        <section className="band">
          <h2 className="lbl band-label">Facts</h2>
          <div className="band-body">
            {failed ? <p className="error small">Couldn't build the facts: {failed}</p> : <Pending label="Extracting the facts that matter…" />}
          </div>
        </section>
      </>
    );
  }

  const offCount = facts.filter((f) => factIsOff(f, run.answers)).length;

  return (
    <>
      <TabHead title={topic}>
        <span className="disp h-xl accent">{offCount}</span>
        <span className="muted">of {facts.length} facts<br />{offLabel(facts, run.answers)}</span>
      </TabHead>
      <section className="band">
        <h2 className="lbl band-label">Key question</h2>
        <div className="band-body row wrap baseline spread">
          <p className="key-question"><Terms text={view.spec.key_question} /></p>
          <div className="legend">
            {Object.values(FACT_STATUS).map((s) => (
              <span key={s.label}><Dot color={s.color} />{s.label}</span>
            ))}
          </div>
        </div>
      </section>
      <section className="band">
        <h2 className="lbl band-label"><Meta items={["Facts", "Flip to test"]} /></h2>
        <ul className="rows facts" aria-live="polite">
          {facts.map((f) => {
            const isOff = factIsOff(f, run.answers);
            const st = FACT_STATUS[f.status] || FACT_STATUS.assumed;
            return (
              <li key={f.id} className={isOff ? "off" : ""}>
                <div className="fact-row">
                  <Switch
                    checked={!isOff}
                    onChange={() => {
                      setAnswer(f.id, isOff ? "yes" : "no");
                      onLook(f.text);
                    }}
                    label={`What if this were different: ${f.text}`}
                  />
                  <span className="fact-status lbl"><Dot color={st.color} />{st.label}</span>
                  <span className="fact-text">{f.text}</span>
                  <SourceLinks ids={f.evidence_ids} onOpen={openEvidence} />
                </div>
                {isOff ? (
                  <div className="fact-detail">
                    <span className="disp accent">If not →</span>
                    <span><Terms text={f.if_changed} /></span>
                  </div>
                ) : (
                  <div className="fact-detail muted small"><span><Terms text={f.why_it_matters} /></span></div>
                )}
              </li>
            );
          })}
        </ul>
      </section>
      {(run.chatFacts || []).length > 0 && (
        <section className="band">
          <h2 className="lbl band-label">You told the chat</h2>
          <ul className="rows chat-facts">
            {run.chatFacts.map((f) => (
              <li key={f.id}>
                <span className="muted">{f.question}</span> <b>{f.answer}</b>
              </li>
            ))}
          </ul>
        </section>
      )}
    </>
  );
}
