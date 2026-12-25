import { useEffect, useRef } from "react";
import "../vendor/viz-renderers.js"; // sets window.VizRenderers (Demo renderers)
import { makeSelection } from "../lib/selection.js";
import { cleanSpec, isOutline } from "../lib/outline.js";
import OutlineView from "./OutlineView.jsx";
import RuleTree from "./RuleTree.jsx";

// Draws an agent-built view spec: comparisons and concept maps with the Demo's renderers,
// rules as a diagram, sequences as an outline.  Items without evidence are hidden.  onSelect receives
// a selection {label, detail, evidenceIds} (see lib/selection.js), or null when it is cleared.

export default function DemoViz({ spec, evidenceById, onSelect, onOpen, chatOpen }) {
  if (!isOutline(spec)) return <DemoRenderer spec={spec} evidenceById={evidenceById} onSelect={onSelect} />;
  if (spec.type === "statute_tree") return <RuleTree spec={spec} evidenceById={evidenceById} onSelect={onSelect} onOpen={onOpen} />;
  return <OutlineView key={(spec?.items || []).map((i) => i.id).join()} spec={spec} evidenceById={evidenceById} onSelect={onSelect} onOpen={onOpen} chatOpen={chatOpen} />;
}

function DemoRenderer({ spec, evidenceById, onSelect }) {
  const mountRef = useRef(null);
  // Keep the latest callback without re-rendering the diagram (which would reset its selection)
  const onSelectRef = useRef(onSelect);
  onSelectRef.current = onSelect;

  useEffect(() => {
    const mount = mountRef.current;
    if (!mount || !window.VizRenderers) return;
    const demoEvidence = {};
    Object.values(evidenceById).forEach((e) => {
      demoEvidence[e.evidence_id] = { evidence_id: e.evidence_id, passage: e.text, citation: e.citation };
    });
    try {
      window.VizRenderers.renderPrimaryView(mount, cleanSpec(spec, evidenceById), demoEvidence, {
        onSelect: (payload) => {
          const item = payload.item || {};
          onSelectRef.current?.(
            makeSelection(
              item.label || item.event || item.location_name || item.relation ||
                (item.row && item.column ? `${item.row} × ${item.column}` : item.id),
              item.description || item.detail || (item.value != null ? String(item.value) : ""),
              payload.evidence_ids || item.evidence_ids
            )
          );
        },
      });
    } catch (err) {
      mount.innerHTML = `<div class="vr-error">Render error: ${String(err.message)}</div>`;
    }
    return () => window.VizRenderers.clearMount(mount);
  }, [spec, evidenceById]);

  return <div className="viz-stage" ref={mountRef} />;
}
