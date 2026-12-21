import { useEffect, useMemo, useState } from "react";
import ChatPanel from "../components/ChatPanel.jsx";
import TracePanel from "../components/TracePanel.jsx";
import ChatViewsTab from "../tabs/ChatViewsTab.jsx";
import { evidenceIndex } from "../lib/exploration.js";
import { runProgress } from "../lib/progress.js";
import { runCounts } from "../lib/stats.js";
import { TAB_LABEL, TABS } from "../lib/tabs.js";
import OverviewTab from "../tabs/OverviewTab.jsx";
import RelationsTab from "../tabs/RelationsTab.jsx";
import OutcomesTab from "../tabs/OutcomesTab.jsx";
import ProfileTab from "../tabs/ProfileTab.jsx";
import SourcesTab from "../tabs/SourcesTab.jsx";
import TimelineTab from "../tabs/TimelineTab.jsx";
import WhatIfTab from "../tabs/WhatIfTab.jsx";
import WhatIfTableTab from "../tabs/WhatIfTableTab.jsx";

// Ask-panel suggestions per tab; `sel` = what is selected there, {item, detail?} or undefined
const SUGGESTIONS = {
  overview: () => ["Explain the summary simply", "What is still unclear?"],
  whatif: (sel) => (sel ? ["What if this is not true?", "Which sources discuss this?"] : ["Which facts matter most?", "What facts are missing?"]),
  whatiftable: (sel) => SUGGESTIONS.whatif(sel),
  profile: () => ["Which statutes matter most here?", "Which case do the others rely on?"],
  outcomes: (sel) => (sel ? ["What do these cases have in common?", "Why did the courts decide this way?"] : ["How did the courts usually decide?", "Which outcomes favour the person who brought the case?"]),
  sources: (sel) => ["Summarise this document", sel?.detail ? `Explain passage ${sel.detail}` : "Which source is most relevant?"],
  timeline: (sel) => ["How has the law changed over time?", sel?.detail ? `Summarise the ${sel.detail} decision` : "Which decision is most recent?"],
  relations: () => ["Explain this in plain words", "Walk me through it step by step"],
  chat: () => ["Explain this graph simply", "Compare the top 3 cases"],
};

// One exploration, split into tabs.  Every tab reads the same run state
// (lib/exploration.js); "source" links jump to the Sources tab's reader.
// The Ask panel (chat) sits beside every tab and follows what you look at.
export default function Exploration({ run, profile, options, userProvince, renderHeader, onExplore, updateRun }) {
  const [tab, setTab] = useState("overview");
  const [focusId, setFocusId] = useState(null); // evidence id shown in the Sources reader
  const [selections, setSelections] = useState({}); // tab → {item, detail?} of the selected thing
  const [showTrace, setShowTrace] = useState(false);
  // chat panel open by default on wide screens; on phones it would cover the page, so it starts closed
  const [chatOpen, setChatOpen] = useState(() => typeof window === "undefined" || window.innerWidth > 960);
  const [chatView, setChatView] = useState(null); // view shown in the "From chat" tab
  const [now, setNow] = useState(Date.now());

  // Re-render while building so progress estimates move
  useEffect(() => {
    if (run.done) return;
    const timer = setInterval(() => setNow(Date.now()), 500);
    return () => clearInterval(timer);
  }, [run.done]);

  const progress = runProgress(run, now);
  const counts = runCounts(run);
  const evidenceById = useMemo(() => evidenceIndex(run), [run.evidence]); // eslint-disable-line react-hooks/exhaustive-deps
  // Colours are relative to the province this exploration focused on
  // (a demo's own province, else the user's).
  const province = run.province || userProvince;
  const provinceLabel = options.provinces.find((p) => p.code === province)?.label || null;

  function openTab(id) {
    setTab(id);
    window.scrollTo({ top: 0 });
  }
  function openEvidence(id) {
    if (!evidenceById[id]) return;
    setFocusId(id);
    openTab("sources");
  }
  // A tab reports what the user is looking at: item = its name, detail = e.g. a passage id or year.
  const onLook = (item, detail = null) =>
    setSelections((s) => (s[tab]?.item === item && s[tab]?.detail === detail ? s : { ...s, [tab]: { item, detail } }));

  const focus = evidenceById[focusId] || run.evidence.find((e) => e.kind === "passage");
  const sel = tab === "sources" && focus ? { item: focus.case_name || focus.citation, detail: focus.evidence_id } : selections[tab];
  // Shown in the Ask panel and sent to the server (chat.py finds evidence ids like "e2" in it).
  const looking = sel ? `${sel.item}${sel.detail ? ` (${sel.detail})` : ""}` : tab === "overview" ? "your question" : "the whole tab";
  const context = `${TAB_LABEL[tab]}: ${looking}`.slice(0, 300); // ChatRequest.context max length
  const asked = run.chat.threads.reduce((n, t) => n + t.msgs.filter((m) => m.role === "user").length, 0);

  const tabs = (
    <nav className="tabs" aria-label="Exploration views">
      {TABS.map((t) => {
        const ready = progress.ready[t.id];
        return (
          <button
            key={t.id}
            type="button"
            className={`tab ${tab === t.id ? "on" : ""}`}
            aria-current={tab === t.id ? "page" : undefined}
            disabled={!ready}
            title={ready ? undefined : "Still building…"}
            onClick={() => openTab(t.id)}
          >
            {t.label}
            {t.count && counts[t.count] > 0 && <sup>{counts[t.count]}</sup>}
          </button>
        );
      })}
    </nav>
  );
  const askButton = (
    <button type="button" className={`pill ask-btn ${chatOpen ? "on" : ""}`} aria-expanded={chatOpen} onClick={() => setChatOpen((o) => !o)}>
      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
        <path d="M4 5h16v11H9l-5 4z" />
      </svg>
      Ask{asked > 0 && <span className="mono small">{asked}</span>}
    </button>
  );

  const shared = {
    run, province, provinceLabel, progress, openEvidence, onExplore, onLook,
    setTab: openTab,
    onTrace: run.traceId ? () => setShowTrace(true) : null,
    setAnswer: (factId, value) => updateRun((r) => ({ ...r, answers: { ...r.answers, [factId]: value } })),
    canWiden: !!userProvince,
    // Case filters and colours shared by Sources, Case profile, Outcomes and Timeline (lib/cases.js)
    filter: run.filter || {},
    setFilter: (f) => updateRun((r) => ({ ...r, filter: Object.fromEntries(Object.entries(f).filter(([, v]) => v != null)) })),
    colorBy: run.colorBy || "jurisdiction",
    setColorBy: (c) => updateRun((r) => ({ ...r, colorBy: c })),
  };

  return (
    <div className="page">
      {renderHeader(tabs, askButton)}
      {!run.done && (
        <div className="progress run-progress" role="progressbar" aria-label="Exploration progress" aria-valuenow={progress.pct} aria-valuemin={0} aria-valuemax={100}>
          <i style={{ width: `${progress.pct}%` }} />
        </div>
      )}
      <div className="explore-body">
        <div className="explore-main">
          {run.errors.length > 0 && (
            <div className="band-errors">
              {run.errors.map((e, i) => (
                <p key={i} className="error small">{e}</p>
              ))}
            </div>
          )}
          <main>
            {tab === "overview" && <OverviewTab {...shared} onAsk={() => setChatOpen(true)} />}
            {tab === "whatif" && <WhatIfTab {...shared} />}
            {tab === "whatiftable" && <WhatIfTableTab {...shared} />}
            {tab === "sources" && <SourcesTab {...shared} focusId={focus?.evidence_id} setFocusId={setFocusId} />}
            {tab === "profile" && <ProfileTab {...shared} />}
            {tab === "outcomes" && <OutcomesTab {...shared} onAsk={() => setChatOpen(true)} />}
            {tab === "timeline" && <TimelineTab {...shared} />}
            {tab === "relations" && <RelationsTab {...shared} />}
            {tab === "chat" && <ChatViewsTab {...shared} focusView={chatView} setFocusView={setChatView} />}
          </main>
          <footer className="footer lbl">Organises retrieved legal sources for exploration. Not legal advice.</footer>
        </div>
        {chatOpen && (
          <ChatPanel
            run={run}
            userId={profile.user_id}
            tab={tab}
            context={context}
            suggestions={SUGGESTIONS[tab](sel)}
            updateRun={updateRun}
            onOpenEvidence={openEvidence}
            onGoTab={openTab}
            onOpenView={(id) => {
              setChatView(id);
              openTab("chat");
            }}
            onClose={() => setChatOpen(false)}
          />
        )}
      </div>
      {showTrace && run.traceId && (
        <TracePanel traceId={run.traceId} live={!run.done} onClose={() => setShowTrace(false)} />
      )}
    </div>
  );
}
