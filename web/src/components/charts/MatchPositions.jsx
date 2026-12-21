// P2: where the retrieved passages sit inside one document.  A track from the start
// (left) to the end (right) of the text, one tick per passage shaded by its own band
// (strong ink, related grey, weak light), so a case that only matches in its headnote
// or list of authorities shows at a glance.  positions: lib/profile.js passagePositions().
import { bandOf } from "../../lib/cases.js";

export default function MatchPositions({ positions, bands }) {
  const where = positions.map((p) => `${p.evidence_id} at ${Math.round(p.at * 100)}%`).join(", ");
  return (
    <span className="match-track" role="img" aria-label={`${positions.length} passages: ${where} of the text`}
      title={`${positions.length} ${positions.length === 1 ? "passage" : "passages"}: ${where} of the text`}>
      {positions.map((p) => (
        <i key={p.evidence_id} className={`band-${bandOf(p.score, bands) || "none"}`}
          style={{ left: `calc(${(p.at * 100).toFixed(1)}% - 1.5px)` }} />
      ))}
    </span>
  );
}
