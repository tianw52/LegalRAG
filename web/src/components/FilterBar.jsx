// Filters as dropdowns, any other active filter as a removable chip, "Clear all", and the
// optional "Colour by" switch.  `more`: facets behind "More filters".
// The filter itself lives in run.filter, shared with the Case Hub.
import { useState } from "react";
import { FACET_TITLE, facetCounts, facetLabel } from "../lib/cases.js";
import FilterPick from "./FilterPick.jsx";
import { Segmented } from "./primitives.jsx";

const PICKS = ["band", "jurisdiction", "court_level"];
const COLOR_BY = [
  { value: "jurisdiction", label: "Jurisdiction" },
  { value: "outcome", label: "Outcome" },
];

export default function FilterBar({ filter, onFilter, cases, more = [], province, provinceLabel, colorBy, onColorBy }) {
  const [open, setOpen] = useState(() => more.some((k) => filter?.[k] != null));
  const active = Object.entries(filter || {}).filter(([, v]) => v != null);
  const picks = open ? [...PICKS, ...more] : PICKS;
  const chips = active.filter(([k]) => !picks.includes(k));
  const set = (k, v) => onFilter({ ...filter, [k]: v });
  return (
    <div className="filter-bar">
      {picks.map((k) => (
        <FilterPick key={k} title={FACET_TITLE[k]} items={facetCounts(cases, k, filter, { province, provinceLabel })}
          selected={filter[k] ?? null} onSelect={(v) => set(k, v)} />
      ))}
      {more.length > 0 && (
        <button type="button" className="link" aria-expanded={open} onClick={() => setOpen(!open)}>{open ? "Fewer filters" : "More filters"}</button>
      )}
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
      {active.length > 0 && <button type="button" className="link" onClick={() => onFilter({})}>Clear all</button>}
      {onColorBy && (
        <div className="filter-colorby">
          <span className="lbl">Colour by</span>
          <Segmented label="Colour by" options={COLOR_BY} value={colorBy} onChange={onColorBy} />
        </div>
      )}
    </div>
  );
}
