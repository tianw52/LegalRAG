// Active filters as removable chips, "Clear all", and the optional "Colour by" switch.
// Shared by Sources, Outcomes and Timeline; the filter itself lives in run.filter.
import { FACET_TITLE, facetCounts, facetLabel } from "../lib/cases.js";
import FilterPick from "./FilterPick.jsx";
import { Segmented } from "./primitives.jsx";

const PICKS = ["band", "jurisdiction", "court_level"];
const COLOR_BY = [
  { value: "jurisdiction", label: "Jurisdiction" },
  { value: "outcome", label: "Outcome" },
];

export default function FilterBar({ filter, onFilter, cases, listed, province, provinceLabel, colorBy, onColorBy }) {
  const active = Object.entries(filter || {}).filter(([, v]) => v != null);
  const controls = cases ? PICKS : listed;
  const chips = controls ? active.filter(([k]) => !controls.includes(k)) : active;
  if (!controls && !active.length && !onColorBy) return null;
  const set = (k, v) => onFilter({ ...filter, [k]: v });
  return (
    <div className="filter-bar">
      {cases && PICKS.map((k) => (
        <FilterPick key={k} title={FACET_TITLE[k]} items={facetCounts(cases, k, filter, { province, provinceLabel })}
          selected={filter[k] ?? null} onSelect={(v) => set(k, v)} />
      ))}
      {chips.length > 0 && (
        <div className="filter-chips" aria-label="Active filters">
          {chips.map(([k, v]) => (
            <button key={k} type="button" className="filter-chip" onClick={() => set(k, null)}
              aria-label={`Remove filter ${FACET_TITLE[k]}: ${facetLabel(k, v, provinceLabel)}`}>
              <span className="muted">{FACET_TITLE[k]}</span>
              <span>{facetLabel(k, v, provinceLabel)}</span>
              <span aria-hidden="true">×</span>
            </button>
          ))}
        </div>
      )}
      {(controls || active.length > 1) && (
        <button type="button" className="link small" disabled={!active.length} onClick={() => onFilter({})}>Clear all</button>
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
