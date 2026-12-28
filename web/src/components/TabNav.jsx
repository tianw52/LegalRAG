import { FACTS, TABS } from "../lib/tabs.js";

// The exploration's tabs, each with a one-line tip on hover and focus.  The facts page belongs
// to the Overview.
export default function TabNav({ tab, ready, badge, onOpen }) {
  return (
    <nav className="tabs" data-guide="tabs" aria-label="Exploration views">
      {TABS.map((t) => (
        <span key={t.id} className="tab-wrap">
          <button type="button" className={`tab ${tab === t.id || (tab === FACTS && t.id === "overview") ? "on" : ""}`} aria-current={tab === t.id ? "page" : undefined}
            aria-describedby={`tip-${t.id}`} aria-disabled={!ready[t.id]} onClick={() => ready[t.id] && onOpen(t.id)}>
            {t.label}
            {t.id === "board" && badge > 0 && <span className="badge">{badge}<span className="sr-only"> kept</span></span>}
          </button>
          <span role="tooltip" id={`tip-${t.id}`} className="tab-tip">{ready[t.id] ? t.tip : "Ready in a moment."}</span>
        </span>
      ))}
    </nav>
  );
}
