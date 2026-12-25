import { FACT_KEY, factState } from "../lib/facts.js";
import Legend from "./Legend.jsx";

export function FactDot({ from }) {
  return <i className={`fact-dot ${from}`} aria-hidden="true" />;
}

export function FactLegend({ facts, answers }) {
  const n = (key) => facts.filter((f) => factState(f, answers).from === key).length;
  return <Legend items={FACT_KEY.map((k) => ({ label: `${k.label} (${n(k.key)})`, mark: `fact ${k.key}` }))} />;
}
