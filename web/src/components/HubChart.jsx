import { useState } from "react";
import { hasOutcomes } from "../lib/cases.js";
import { CHARTS, chartRows } from "../lib/hub.js";
import JurisdictionMap from "./charts/JurisdictionMap.jsx";
import PlaceMap from "./charts/PlaceMap.jsx";
import YearDots from "./charts/YearDots.jsx";

const TOP = 6;

// One chart of the Case Hub, on the hub (click to filter) or on My board (as it was kept).
//   cases  the sources the filters leave; all  every source
export default function HubChart({ chart, all, cases, filter, setFilter, province, provinceLabel, height = 300, names, selectedId, onSelect, colorFor, facet }) {
  const key = facet || CHARTS[chart].facet;
  const pick = setFilter && ((value) => setFilter({ ...filter, [key]: value }));
  if (chart === "year") {
    return <YearDots cases={cases} all={all} height={height} names={names} selected={filter.years} onYears={pick || (() => {})}
      selectedId={selectedId} onSelect={onSelect || (() => {})} colorFor={colorFor} />;
  }
  if (chart === "jurisdiction") {
    return pick
      ? <JurisdictionMap cases={cases} all={all} province={province} selected={filter.place} onPick={pick} height={names ? "64vh" : height} wheel={names}
          filter={filter} setFilter={setFilter} colorFor={colorFor} selectedId={selectedId} onSelect={onSelect} />
      : <PlaceMap cases={cases} all={all} province={province} selected={filter.place} zoom={1.4} />;
  }
  if (key !== "court" && key !== "statute" && key !== "length" && !hasOutcomes(all)) return <p className="muted">No outcomes for these sources.</p>;
  return <BarRows rows={chartRows(chart, all, filter, { province, provinceLabel, facet: key })} selected={filter[key]} onPick={pick} />;
}

function BarRows({ rows, selected, onPick }) {
  const [more, setMore] = useState(false);
  const max = Math.max(1, ...rows.map((r) => r.count));
  const shown = more ? rows : rows.filter((r, i) => i < TOP || r.value === selected);
  const Row = onPick ? "button" : "div";
  if (!rows.length) return <p className="muted">Nothing in common here.</p>;
  return (
    <div className="bar-rows">
      {shown.map((r) => {
        const on = selected === r.value;
        return (
          <Row key={r.value} className={`bar-row ${on ? "on" : ""}`} {...(onPick && { type: "button", "aria-pressed": on, onClick: () => onPick(on ? null : r.value) })}>
            <span>{r.label}</span>
            <span className="bar-track" aria-hidden="true"><i style={{ width: `${(r.count / max) * 100}%` }} /></span>
            <b>{r.count}</b>
          </Row>
        );
      })}
      {rows.length > TOP && <button type="button" className="link" onClick={() => setMore(!more)}>{more ? "Show fewer" : `Show all ${rows.length}`}</button>}
    </div>
  );
}
