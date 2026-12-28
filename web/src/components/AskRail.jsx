const LABEL = {
  overview: "Ask about this answer", facts: "Ask about the facts", map: "Ask about similar cases",
  sources: "Ask about these sources", hub: "Ask about these cases", board: "Ask for a chart",
};

// The closed Ask panel: a narrow bar at the right edge of every page.
export default function AskRail({ tab, news, onOpen }) {
  return (
    <button type="button" className="ask-rail" data-guide="chat" aria-expanded={false} onClick={onOpen}>
      <span className="ask-icon">
        <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true"><path d="M4 5h16v11H9l-5 4z" /></svg>
        {news && <i className="ask-dot" />}
      </span>
      <b>{LABEL[tab]}</b>
      {news && <span className="sr-only">New reply</span>}
    </button>
  );
}
