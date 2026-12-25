// Build progress of one run (search progress, locked tabs), out of 100%.
// Stages follow the engine (legalrag/explore/engine.py); facts and summary
// run in parallel, the legal test starts once the planner has chosen it.
// While a stage runs its bar is an estimate from `expect` (seconds); it only
// completes when the real event arrives.

export const STAGES = [
  { id: "understand", label: "Reading your question", w: 10, expect: 8 },
  { id: "sources", label: "Finding the best sources", w: 30, expect: 30 },
  { id: "summary", label: "Writing the short answer", w: 15, expect: 45 },
  { id: "facts", label: "Working out which facts matter", w: 25, expect: 45 },
  { id: "relations", label: "Drawing the legal test", w: 20, expect: 60 },
];

// [start, end] milestones per stage (keys of run.marks; "start" = run.startedAt)
const SPANS = {
  understand: ["start", "retrieving"],
  sources: ["retrieving", "evidence"],
  facts: ["evidence", "fact_toggle"],
  summary: ["evidence", "plan"],
  relations: ["plan", "relations"],
};
const FAILURE = { facts: "fact_toggle", summary: "plan" };

export function runProgress(run, now = Date.now()) {
  const at = (m) => (m === "start" ? run.startedAt : run.marks[m]);
  let total = 0;
  const stages = STAGES.map((st) => {
    const [from, to] = SPANS[st.id];
    const start = at(from);
    let end = at(to);
    // A run that ended (done/error) settles stages whose event never came
    if (!end && run.done) end = run.marks.done;
    const failed = !!(FAILURE[st.id] && run.viewErrors[FAILURE[st.id]]) || (run.done && !at(to) && st.id !== "relations");
    let fr = 0;
    if (end) fr = 1;
    else if (start) fr = Math.min(0.92, 1 - Math.exp(-(now - start) / 1000 / st.expect));
    total += st.w * fr;
    const status = end ? (failed ? "failed" : "done") : start ? "running" : "queued";
    return { ...st, status, fr, seconds: end && start ? (end - start) / 1000 : null };
  });
  const by = Object.fromEntries(stages.map((s) => [s.id, s]));
  const settled = (id) => by[id].status === "done" || by[id].status === "failed";
  const listed = settled("sources") && Boolean(run.done || run.marks.case_landscape); // the list of cases follows the passages
  return {
    stages,
    pct: run.done ? 100 : Math.min(99, Math.round(total)),
    elapsed: Math.round(((run.marks.done || now) - run.startedAt) / 1000),
    running: stages.filter((s) => s.status === "running"),
    ready: {
      overview: true,
      map: listed,
      sources: listed,
      hub: listed,
      board: true,
      facts: settled("facts") || settled("relations"),
    },
  };
}
