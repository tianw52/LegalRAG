// A case's outcome as a chip: the court's own words, coloured by who succeeded
// (lib/cases.js SUCCEEDED).  Renders nothing when there is no outcome data
// (statute, old demo, cards index not restored); "Outcome unknown" when the
// extraction found no checkable result.  `compact` keeps it to one line
// (ellipsis), with the full text on hover, for table cells.
import { OUTCOME_GROUPS, SUCCEEDED, outcomeLabel } from "../lib/cases.js";

const GROUP = Object.fromEntries(OUTCOME_GROUPS.map((g) => [g.key, g.label]));
const WHO = Object.fromEntries(SUCCEEDED.map((s) => [s.key, s]));

export default function OutcomeChip({ outcome, compact = false }) {
  const text = outcomeLabel(outcome);
  if (!text) return null;
  const unknown = outcome.group === "unknown";
  const who = WHO[outcome.succeeded] || WHO.unclear;
  const title = unknown
    ? "No result could be checked against the decision text"
    : `${text}. ${GROUP[outcome.group]}. ${who.label}.`;
  return (
    <span className={`outcome-chip ${unknown ? "unknown" : ""} ${compact ? "compact" : ""}`} title={title}>
      {!unknown && <i className="dot" style={{ background: who.color }} aria-hidden="true" />}
      <span className="outcome-text">{text}</span>
    </span>
  );
}
