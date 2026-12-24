import { useLayoutEffect, useRef, useState } from "react";
import { cardAbove, cardLeft } from "../../lib/nearby.js";
import { BANDS, courtOrPlace } from "../../lib/cases.js";

export const TIP_GAP = 14;

export const onScreen = (el, y) => el.offsetParent.getBoundingClientRect().top + y;
export const beside = (above, y, height, top = y) => (above ? { bottom: height - top + TIP_GAP } : { top: y + TIP_GAP });

export default function ChartTip({ x, y, top, width, height, children }) {
  const ref = useRef(null);
  const [at, setAt] = useState({ visibility: "hidden" });
  useLayoutEffect(() => {
    const el = ref.current;
    const above = cardAbove(onScreen(el, y), el.offsetHeight + TIP_GAP, window.innerHeight);
    setAt({ left: cardLeft(x, width, el.offsetWidth).left, ...beside(above, y, height, top) });
  }, [x, y, top, width, height]);
  return <div ref={ref} className="chart-tip" style={at} aria-hidden="true">{children}</div>;
}

export function CaseTip({ c, color, children }) {
  return (
    <>
      <b>{c.case_name || c.citation}</b>
      <span>{[courtOrPlace(c), c.year].filter(Boolean).join(", ")}</span>
      <span className="chart-tip-own"><i style={{ background: color }} />{children}</span>
    </>
  );
}

export function relevanceText(c) {
  if (c.relevance == null) return "No relevance score";
  const band = BANDS.find((b) => b.key === c.band)?.label.toLowerCase();
  return `Relevance ${c.relevance.toFixed(2)}${band ? `, ${band}` : ""}`;
}
