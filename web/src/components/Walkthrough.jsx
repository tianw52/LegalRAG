import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { litArea, placeCard, scrollFor } from "../lib/walkthrough.js";

const PAD = 12;
const MOVE_MS = 250;
const STOPS = "a[href], button:not(:disabled), select, textarea, input, [tabindex]:not([tabindex='-1'])";

const target = (id) => document.querySelector(`[data-guide="${id}"]`);
const windowSize = () => ({ w: document.documentElement.clientWidth, h: window.innerHeight });
const sizeOf = (el) => ({ w: el.offsetWidth, h: el.offsetHeight });
const stopsIn = (el) => [el, ...el.querySelectorAll(STOPS)].filter((e) => e.matches(STOPS) && e.getClientRects().length);

// One section of the page lit, the rest under a shade, and a card that explains the section
// (lib/walkthrough.js).  The lit section keeps working; the shade takes the other clicks.
// Steps whose section is not on the page are left out.
//   onStep(id)    a step is shown
//   onAction(id)  the last step's own button, when it has one (`action`); else it closes
export default function Walkthrough({ steps: all, onStep, onAction, onClose }) {
  const [steps, setSteps] = useState([]);
  const [index, setIndex] = useState(0);
  const [at, setAt] = useState(null); // {lit, card}
  const [moving, setMoving] = useState(false);
  const cardRef = useRef(null);
  const nextRef = useRef(null);
  const step = steps[index];
  const last = index === steps.length - 1;

  // Once the page itself is drawn: it can open together with the walkthrough
  useLayoutEffect(() => setSteps(all.filter((s) => target(s.id))), []); // eslint-disable-line react-hooks/exhaustive-deps

  // Bring the section into view, then follow it: it moves when the page scrolls or changes size
  useLayoutEffect(() => {
    if (!step) return undefined;
    onStep?.(step.id);
    const by = scrollFor(target(step.id).getBoundingClientRect(), sizeOf(cardRef.current), windowSize());
    if (by) window.scrollBy({ top: by, behavior: "instant" });
    let frame;
    let before = "";
    const follow = () => {
      const el = target(step.id);
      if (el) {
        const view = windowSize();
        const lit = litArea(el.getBoundingClientRect(), step.pad ?? PAD, view);
        const next = { lit, card: placeCard(lit, sizeOf(cardRef.current), view, step.side) };
        const now = JSON.stringify(next);
        if (now !== before) setAt(next);
        before = now;
      }
      frame = requestAnimationFrame(follow);
    };
    follow();
    nextRef.current.focus({ preventScroll: true });
    if (at) setMoving(true); // the first step appears in place
    const timer = setTimeout(() => setMoving(false), MOVE_MS);
    return () => {
      cancelAnimationFrame(frame);
      clearTimeout(timer);
    };
  }, [step]); // eslint-disable-line react-hooks/exhaustive-deps

  // Escape skips; Tab stays in the card and the lit section
  useEffect(() => {
    if (!step) return undefined;
    const onKey = (e) => {
      if (e.isComposing) return;
      if (e.key === "Escape") onClose();
      if (e.key !== "Tab") return;
      const lit = target(step.id);
      const stops = [...stopsIn(cardRef.current), ...(lit ? stopsIn(lit) : [])];
      const i = stops.indexOf(document.activeElement);
      e.preventDefault();
      stops[(Math.max(i, e.shiftKey ? 0 : -1) + (e.shiftKey ? -1 : 1) + stops.length) % stops.length].focus();
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [step, onClose]);

  if (!step) return null;
  const { lit, card } = at || { lit: { x: 0, y: 0, w: 0, h: 0 }, card: { x: 0, y: 0 } };
  const shades = [
    { left: 0, top: 0, right: 0, height: lit.y },
    { left: 0, top: lit.y + lit.h, right: 0, bottom: 0 },
    { left: 0, top: lit.y, width: lit.x, height: lit.h },
    { left: lit.x + lit.w, top: lit.y, right: 0, height: lit.h },
  ];
  return createPortal(
    <div className={`guide ${moving ? "moving" : ""}`}>
      {shades.map((style, i) => <div key={i} className="guide-shade" style={style} onMouseDown={(e) => e.preventDefault()} />)}
      <div className={`guide-lit lit-${step.id}`} style={{ left: lit.x, top: lit.y, width: lit.w, height: lit.h }} />
      <section ref={cardRef} className="guide-card" role="dialog" aria-labelledby="guide-title" aria-describedby="guide-text" style={{ left: card.x, top: card.y }}>
        {card.side && <i className={`guide-arrow ${card.side}`} style={{ [card.side === "right" || card.side === "left" ? "top" : "left"]: card.arrow }} aria-hidden="true" />}
        <header>
          <h2 id="guide-title" className="h-sub">{step.title}</h2>
          {(!last || step.action) && <button type="button" className="link muted" onClick={onClose}>Skip</button>}
        </header>
        <p id="guide-text">{step.text}</p>
        <footer>
          <span className="muted grow">{index + 1} of {steps.length}</span>
          {index > 0 && <button type="button" className="link" onClick={() => setIndex(index - 1)}>Back</button>}
          <button ref={nextRef} type="button" className="btn primary"
            onClick={() => (!last ? setIndex(index + 1) : step.action ? onAction(step.id) : onClose())}>
            {last ? step.action || "Done" : "Next"}
          </button>
        </footer>
      </section>
    </div>,
    document.body
  );
}
