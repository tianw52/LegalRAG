import { Fragment, useId, useRef, useState } from "react";
import { splitTerms } from "../lib/glossary.js";

const WIDTH = 260;

export default function Terms({ text }) {
  return splitTerms(text).map((p, i) =>
    (typeof p === "string" ? <Fragment key={i}>{p}</Fragment> : <Term key={i} {...p} />));
}

export function useNote() {
  const ref = useRef(null);
  const [at, setAt] = useState(null);
  const show = () => {
    const box = ref.current.getBoundingClientRect();
    const left = Math.max(8, Math.min(box.left, window.innerWidth - WIDTH - 8));
    const below = box.bottom + 140 < window.innerHeight;
    setAt(below ? { left, top: box.bottom + 6 } : { left, bottom: window.innerHeight - box.top + 6 });
  };
  return { ref, at, show, hide: () => setAt(null) };
}

export function Term({ word, term, meaning }) {
  const id = useId();
  const { ref, at, show, hide } = useNote();
  return (
    <span className="term-wrap" onMouseEnter={show} onMouseLeave={hide}>
      <button ref={ref} type="button" className="term" aria-describedby={at ? id : undefined}
        onFocus={show} onBlur={hide} onClick={show} onKeyDown={(e) => e.key === "Escape" && hide()}>
        {word}
      </button>
      {at && (
        <span id={id} role="tooltip" className="term-note" style={at}>
          {term.toLowerCase() !== word.toLowerCase() && <b>{term}: </b>}{meaning}
        </span>
      )}
    </span>
  );
}
