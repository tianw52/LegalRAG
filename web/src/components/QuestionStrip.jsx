import { useState } from "react";
import { shortModel } from "../lib/exploration.js";
import { whereOf, whereText } from "../lib/where.js";

// The question on every tab: one line, with what was searched and how behind "Details".
export default function QuestionStrip({ run, progress, onChange, onWiden, onRunLive, onTrace }) {
  const [open, setOpen] = useState(false);
  const where = whereOf(run);
  const demo = run.demo;
  const model = shortModel(demo?.model || run.llmModel);
  const built = demo ? Math.round(demo.totalS) : progress.elapsed;
  return (
    <section className="strip" aria-label="Your question">
      <div className="strip-row">
        <p className={open ? "" : "clip"}>{run.question}</p>
        <button type="button" className="link" aria-expanded={open} onClick={() => setOpen(!open)}>{open ? "Hide details" : "Details"}</button>
        <button type="button" className="link" onClick={onChange}>Change search</button>
      </div>
      {open && (
        <div className="strip-more">
          <span>
            Searched: {whereText(where)}{run.query?.relaxed && ", then all of Canada because there were few local sources"}
          </span>
          {run.done && where.province !== "all" && <button type="button" className="link" onClick={onWiden}>Search all of Canada</button>}
          {run.done && run.stage !== "error" && <span>{demo ? "Example prepared in advance" : "Built"} in {built} s{model && ` with ${model}`}</span>}
          {demo && <button type="button" className="link" onClick={onRunLive}>Run it live</button>}
          {onTrace && <button type="button" className="link" onClick={onTrace}>Under the hood</button>}
        </div>
      )}
    </section>
  );
}
