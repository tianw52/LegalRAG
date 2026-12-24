import { useEffect, useMemo, useState } from "react";
import ChatPanel from "../components/ChatPanel.jsx";
import TabBoundary from "../components/TabBoundary.jsx";
import TracePanel from "../components/TracePanel.jsx";
import ChatViewsTab from "../tabs/ChatViewsTab.jsx";
import { coverageNote } from "../lib/coverage.js";
import { evidenceIndex } from "../lib/exploration.js";
import { runProgress } from "../lib/progress.js";
import { TAB_LABEL, TABS } from "../lib/tabs.js";
import OverviewTab from "../tabs/OverviewTab.jsx";
import RelationsTab from "../tabs/RelationsTab.jsx";
import OutcomesTab from "../tabs/OutcomesTab.jsx";
import ProfileTab from "../tabs/ProfileTab.jsx";
import SourcesTab from "../tabs/SourcesTab.jsx";
import TimelineTab from "../tabs/TimelineTab.jsx";
import WhatIfTab from "../tabs/WhatIfTab.jsx";
import CaseMapTab from "../tabs/CaseMapTab.jsx";
import CorpusMapTab from "../tabs/CorpusMapTab.jsx";
import WhatIfTableTab from "../tabs/WhatIfTableTab.jsx";

const CHAT_OVER_PAGE = 960;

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
  place: () => ["Which courts decided these cases?", "Do decisions from other provinces count here?"],
  map: () => ["Which courts decided these cases?", "Compare the top 3 cases"],
  chat: () => ["Explain this graph simply", "Compare the top 3 cases"],
};

// One exploration, split into tabs.  Every tab reads the same run state
// (lib/exploration.js); "source" links jump to the Sources tab's reader.
// The Ask panel (chat) sits beside every tab and follows what you look at.
export default function Exploration({ run, nav, go, profile, options, userProvince, renderHeader, onExplore, updateRun }) {
  const tab = TAB_LABEL[nav.tab] ? nav.tab : "overview";
  const focusId = nav.focusId || null; // evidence id shown in the Sources reader
  const [selections, setSelections] = useState({}); // tab → {item, detail?} of the selected thing
  const [showTrace, setShowTrace] = useState(false);
  const [chatOpen, setChatOpen] = useState(() => typeof window === "undefined" || window.innerWidth > CHAT_OVER_PAGE);
  const [focusAsk, setFocusAsk] = useState(0);
  const [now, setNow] = useState(Date.now());

  // Re-render while building so progress estimates move
  useEffect(() => {
    if (run.done) return;
    const timer = setInterval(() => setNow(Date.now()), 500);
    return () => clearInterval(timer);
  }, [run.done]);

  const progress = runProgress(run, now);
  const evidenceById = useMemo(() => evidenceIndex(run), [run.evidence]); // eslint-disable-line react-hooks/exhaustive-deps
  // Colours are relative to the province this exploration focused on
  // (a demo's own province, else the user's).
  const province = run.province || userProvince;
  const provinceLabel = options.provinces.find((p) => p.code === province)?.label || null;

  function openTab(id, extra = {}) {
    go({ ...nav, jump: 0, ...extra, tab: id }, { replace: id === tab });
    window.scrollTo({ top: 0 });
  }
  const readSource = (id) => ({ focusId: id, jump: (nav.jump || 0) + 1 });
  function openEvidence(id) {
    if (evidenceById[id]) openTab("sources", readSource(id));
  }
  // A tab reports what the user is looking at: item = its name, detail = e.g. a passage id or year.
  const onLook = (item, detail = null) =>
    setSelections((s) => (s[tab]?.item === item && s[tab]?.detail === detail ? s : { ...s, [tab]: { item, detail } }));

  const focus = evidenceById[focusId] || run.evidence.find((e) => e.kind === "passage");
  const sel = tab === "sources" && focus ? { item: focus.case_name || focus.citation, detail: focus.evidence_id } : selections[tab];
  // Shown in the Ask panel and sent to the server (chat.py finds evidence ids like "e2" in it).
  const looking = sel ? `${sel.item}${sel.detail ? ` (${sel.detail})` : ""}` : tab === "overview" ? "your question" : "the whole tab";
  const context = `${TAB_LABEL[tab]}: ${looking}`.slice(0, 300); // ChatRequest.context max length
  const chatMsgs = run.chat.threads.flatMap((t) => t.msgs);
  const asked = chatMsgs.filter((m) => m.role === "user").length;
  const answered = chatMsgs.filter((m) => m.role === "assistant" && !m.pending).length;
  const [seen, setSeen] = useState(answered);
  useEffect(() => {
    if (chatOpen) setSeen(answered);
  }, [chatOpen, answered]);
  const newReply = !chatOpen && answered > seen;

  const askNow = () => {
    setChatOpen(true);
    setFocusAsk((n) => n + 1);
  };
  const fromChat = (show) => (id) => {
    if (window.innerWidth <= CHAT_OVER_PAGE) setChatOpen(false);
    show(id);
  };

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
            title={ready ? undefined : t.id === "chat" && run.done ? "Empty until you ask the chat for a chart or a map" : "Still building…"}
            onClick={() => openTab(t.id)}
          >
            {t.label}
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
      {newReply && <><i className="ask-dot" aria-hidden="true" /><span className="sr-only">New reply</span></>}
    </button>
  );

  const shared = {
    run, province, provinceLabel, progress, openEvidence, onExplore, onLook, chatOpen,
    coverage: coverageNote(province, options.documents),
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
            <TabBoundary key={tab}>
              {tab === "overview" && <OverviewTab {...shared} onAsk={askNow} />}
              {tab === "whatif" && <WhatIfTab {...shared} />}
              {tab === "whatiftable" && <WhatIfTableTab {...shared} />}
              {tab === "sources" && <SourcesTab {...shared} focusId={focus?.evidence_id} jump={nav.jump || 0}
                setFocusId={(id) => go({ ...nav, ...readSource(id) }, { replace: true })} />}
              {tab === "profile" && <ProfileTab {...shared} />}
              {tab === "outcomes" && <OutcomesTab {...shared} onAsk={askNow} />}
              {tab === "timeline" && <TimelineTab {...shared} />}
              {tab === "relations" && <RelationsTab {...shared} />}
              {tab === "place" && <CaseMapTab {...shared} />}
              {tab === "map" && <CorpusMapTab {...shared} />}
              {tab === "chat" && <ChatViewsTab {...shared} focusView={nav.chatView} setFocusView={(id) => go({ ...nav, chatView: id }, { replace: true })} />}
            </TabBoundary>
          </main>
          <footer className="footer lbl">Organises retrieved legal sources for exploration. Not legal advice.</footer>
        </div>
        <ChatPanel
          run={run}
          sources={evidenceById}
          userId={profile.user_id}
          tab={tab}
          context={context}
          suggestions={SUGGESTIONS[tab](sel)}
          updateRun={updateRun}
          open={chatOpen}
          focusAsk={focusAsk}
          onOpenEvidence={(id) => evidenceById[id] && fromChat(openEvidence)(id)}
          onGoTab={fromChat((id) => openTab(id))}
          onOpenView={fromChat((id) => openTab("chat", { chatView: id }))}
          onClose={() => setChatOpen(false)}
        />
      </div>
      {showTrace && run.traceId && (
        <TracePanel traceId={run.traceId} live={!run.done} onClose={() => setShowTrace(false)} />
      )}
    </div>
  );
}
