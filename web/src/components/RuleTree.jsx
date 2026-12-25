import { useMemo } from "react";
import { cleanDetail, cleanLabel, outline, sourcesOf } from "../lib/outline.js";
import { makeSelection } from "../lib/selection.js";
import { layoutRules } from "../lib/tree.js";
import { useKept } from "../lib/useKept.js";
import SourceRows from "./SourceRows.jsx";
import TreeDiagram from "./TreeDiagram.jsx";

const CATEGORY = { grant: "Rule", right: "Right", condition: "Condition", restriction: "Restriction", exception: "Exception" };

// A rule and its parts as a diagram; the chosen part's text and sources are below it.
export default function RuleTree({ spec, evidenceById, onSelect, onOpen }) {
  const layout = useMemo(() => layoutRules(outline(spec.items || [])), [spec]);
  const [chosen, setChosen] = useKept(spec, "chosen", null);
  if (!layout.cells.length) return <p className="muted">Nothing in this map is backed by a source, so it is not shown.</p>;
  const { item } = (layout.cells.find((c) => c.node.item.id === chosen) || layout.cells[0]).node;
  const textOf = (node) => cleanLabel(node.item.label);
  return (
    <>
      <TreeDiagram label="Rules" layout={layout} selected={item.id} textOf={textOf} lit={() => true} onSelect={(node) => {
        setChosen(node.item.id);
        onSelect?.(makeSelection(textOf(node), cleanDetail(node.item.detail, evidenceById), node.item.evidence_ids));
      }} />
      <section className="lt-step" aria-live="polite">
        <div className="lt-step-text">
          {CATEGORY[item.category] && <span className="muted">{CATEGORY[item.category]}</span>}
          <h3 className="h-sub">{cleanLabel(item.label)}</h3>
          {item.detail && <p>{cleanDetail(item.detail, evidenceById)}</p>}
          <SourceRows sources={sourcesOf(item.evidence_ids, evidenceById).slice(0, 3)} onOpen={onOpen} />
        </div>
      </section>
    </>
  );
}
