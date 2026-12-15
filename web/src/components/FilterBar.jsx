// Active filters as removable chips, "Clear all", and the optional "Colour by" switch.
// Shared by Sources, Outcomes and Timeline; the filter itself lives in run.filter.
import { FACET_TITLE, facetLabel } from "../lib/cases.js";
import { Segmented } from "./primitives.jsx";

const COLOR_BY = [
  { value: "jurisdiction", label: "Jurisdiction" },
  { value: "outcome", label: "Outcome" },
];

export default function FilterBar({ filter, onFilter, provinceLabel, colorBy, onColorBy }) {
  const active = Object.entries(filter || {}).filter(([, v]) => v != null);
  if (!active.length && !onColorBy) return null;
  return (
    <div className="filter-bar">
      {active.length > 0 && (
        <div className="filter-chips" aria-label="Active filters">
          {active.map(([k, v]) => (
            <button key={k} type="button" className="filter-chip" onClick={() => onFilter({ ...filter, [k]: null })}
              aria-label={`Remove filter ${FACET_TITLE[k]}: ${facetLabel(k, v, provinceLabel)}`}>
              <span className="muted">{FACET_TITLE[k]}</span>
              <span>{facetLabel(k, v, provinceLabel)}</span>
              <span aria-hidden="true">×</span>
            </button>
          ))}
          {active.length > 1 && <button type="button" className="link small" onClick={() => onFilter({})}>Clear all</button>}
        </div>
      )}
      {onColorBy && (
        <div className="filter-colorby">
          <span className="lbl">Colour by</span>
          <Segmented label="Colour by" options={COLOR_BY} value={colorBy} onChange={onColorBy} />
        </div>
      )}
    </div>
  );
}
