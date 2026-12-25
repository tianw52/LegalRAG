import { useEffect, useRef, useState } from "react";
import KeepButton from "./KeepButton.jsx";
import SourceRows from "./SourceRows.jsx";
import ViewBody from "./ViewBody.jsx";
import { sourcesOf } from "../lib/outline.js";

// One chart, large, with the sources behind the part you click.
export default function ViewDialog({ view, evidenceById, isKept, onKeep, onOpenEvidence, onClose }) {
  const ref = useRef(null);
  const [selection, setSelection] = useState(null);
  useEffect(() => {
    ref.current.showModal();
  }, []);
  return (
    <dialog ref={ref} className="view-dialog" aria-label={view.title} onClose={onClose}
      onClick={(e) => e.target === ref.current && ref.current.close()}>
      <div className="view-dialog-in">
        <header>
          <h2 className="disp h-l">{view.title}</h2>
          <KeepButton item={{ type: "view", ref: view.view_id }} isKept={isKept} onKeep={onKeep} />
          <button type="button" className="btn primary" onClick={() => ref.current.close()}>Close</button>
        </header>
        {view.description && <p>{view.description}</p>}
        <ViewBody view={view} evidenceById={evidenceById} selected={selection} onSelect={setSelection} onOpen={onOpenEvidence} chatOpen />
        {selection && (
          <section aria-live="polite" className="view-picked">
            <h3 className="h-sub">{selection.label}</h3>
            <SourceRows sources={sourcesOf(selection.evidenceIds, evidenceById)} onOpen={onOpenEvidence} />
          </section>
        )}
      </div>
    </dialog>
  );
}
