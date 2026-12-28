import { useEffect, useMemo, useState } from "react";
import AskRail from "../components/AskRail.jsx";
import ChatPanel from "../components/ChatPanel.jsx";
import PaneDivider from "../components/PaneDivider.jsx";
import QuestionStrip from "../components/QuestionStrip.jsx";
import TabBoundary from "../components/TabBoundary.jsx";
import TabNav from "../components/TabNav.jsx";
import TracePanel from "../components/TracePanel.jsx";
import ViewDialog from "../components/ViewDialog.jsx";
import Walkthrough from "../components/Walkthrough.jsx";
import { isKept, toggleKept } from "../lib/board.js";
import { coverageNote } from "../lib/coverage.js";
import { evidenceIndex } from "../lib/exploration.js";
import { runProgress } from "../lib/progress.js";
import { TAB_LABEL, tabId } from "../lib/tabs.js";
import { RESULT_STEPS, firstTime } from "../lib/walkthrough.js";
import { whereOf } from "../lib/where.js";
import BoardTab from "../tabs/BoardTab.jsx";
import CorpusMapTab from "../tabs/CorpusMapTab.jsx";
import FactsPage from "../tabs/FactsPage.jsx";
import HubTab from "../tabs/HubTab.jsx";
import OverviewTab from "../tabs/OverviewTab.jsx";
import SourcesTab from "../tabs/SourcesTab.jsx";

const CHAT_OVER_PAGE = 960;

// Ask-panel suggestions per tab; `sel` = what is selected there, {item, detail?} or undefined
const SUGGESTIONS = {
  overview: () => ["Explain the summary simply", "What is still unclear?"],
  facts: (sel) => (sel ? ["What if this is not true?", "Which sources discuss this?"] : ["Which facts matter most?", "What facts are missing?"]),
  map: () => ["Which courts decided these cases?", "Compare the top 3 cases"],
  sources: (sel) => ["Summarise this document", sel?.detail ? `Explain passage ${sel.detail}` : "Which source is most relevant?"],
  hub: () => ["Chart the outcomes by court", "What do these cases have in common?"],
  board: () => ["Chart the cases by court", "Compare the top 3 cases"],
};

// One exploration, split into tabs.  Every tab reads the same run state
// (lib/exploration.js); "source" links jump to the Sources tab's reader.
// The Ask panel (chat) opens beside every tab and follows what you look at.
export default function Exploration({ run, nav, go, profile, options, userProvince, renderHeader, onExplore, onChangeSearch, updateRun }) {
  const tab = tabId(nav.tab);
  const focusId = nav.focusId || null; // evidence id shown in the Sources reader
  const [selections, setSelections] = useState({}); // tab → {item, detail?} of the selected thing
  const [showTrace, setShowTrace] = useState(false);
  const [chatOpen, setChatOpen] = useState(false);
  const [enlarged, setEnlarged] = useState(null); // view_id of a chart opened from the chat or the board
  const [focusAsk, setFocusAsk] = useState(0);
  const [now, setNow] = useState(Date.now());
  const [guide, setGuide] = useState(false);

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
    go({ page: nav.page, runId: nav.runId, focusId, jump: 0, ...extra, tab: id }, { replace: id === tab });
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
  const looking = sel ? `${sel.item}${sel.detail ? ` (${sel.detail})` : ""}` : tab === "overview" ? "your question" : "the whole page";
  const context = `${TAB_LABEL[tab]}: ${looking}`.slice(0, 300); // ChatRequest.context max length
  const answered = run.chat.threads.flatMap((t) => t.msgs).filter((m) => m.role === "assistant" && !m.pending).length;
  const [seen, setSeen] = useState(answered);
  useEffect(() => {
    if (chatOpen) setSeen(answered);
  }, [chatOpen, answered]);

  // The walkthrough explains a finished result on the Overview; going elsewhere ends it
  const finished = Boolean(run.done && run.plan);
  useEffect(() => {
    if (tab !== "overview" || chatOpen) setGuide(false);
    else if (finished && !showTrace && firstTime(profile.user_id, "result")) setGuide(true);
  }, [tab, chatOpen, finished, showTrace, profile.user_id]);
  const showAround = () => {
    setChatOpen(false);
    if (tab !== "overview") openTab("overview");
    setGuide(true);
  };

  const askNow = () => {
    setChatOpen(true);
    setFocusAsk((n) => n + 1);
  };
  const fromChat = (show) => (id) => {
    if (window.innerWidth <= CHAT_OVER_PAGE) setChatOpen(false);
    show(id);
  };
  const where = whereOf(run);

  const shared = {
    run, province, provinceLabel, progress, openEvidence, onExplore, onLook, chatOpen, nav,
    onAsk: askNow,
    onEnlarge: setEnlarged,
    isKept: (item) => isKept(run, item),
    onKeep: (item) => updateRun((r) => toggleKept(r, item)),
    coverage: coverageNote(province, options.documents),
    setTab: openTab,
    setAnswer: (factId, value) => updateRun((r) => ({ ...r, answers: { ...r.answers, [factId]: value } })),
    updateRun,
    // Case filters and colours shared by Sources, Similar cases and Case Hub (lib/cases.js)
    filter: run.filter || {},
    setFilter: (f) => updateRun((r) => ({ ...r, filter: Object.fromEntries(Object.entries(f).filter(([, v]) => v != null)) })),
    colorBy: run.colorBy || "jurisdiction",
    setColorBy: (c) => updateRun((r) => ({ ...r, colorBy: c })),
  };

  return (
    <div className="page">
      {renderHeader(<TabNav tab={tab} ready={progress.ready} badge={run.board?.length || 0} onOpen={openTab} />, finished ? showAround : null)}
      {!run.done && (tab !== "overview" || run.plan) && (
        <div className="progress run-progress" role="progressbar" aria-label="Search progress" aria-valuenow={progress.pct} aria-valuemin={0} aria-valuemax={100}>
          <i style={{ width: `${progress.pct}%` }} />
        </div>
      )}
      <div className="explore-body">
        <div className="explore-main">
          <QuestionStrip run={run} progress={progress} onChange={() => onChangeSearch(run.question, where)}
            onWiden={() => onExplore(run.question, { ...where, province: "all" })}
            onRunLive={() => onExplore(run.question, where)}
            onTrace={run.traceId ? () => setShowTrace(true) : null} />
          {run.errors.length > 0 && (
            <div className="band-errors">
              {run.errors.map((e, i) => <p key={i} className="error">{e}</p>)}
            </div>
          )}
          <main>
            <TabBoundary key={tab}>
              {tab === "overview" && <OverviewTab {...shared} />}
              {tab === "facts" && <FactsPage {...shared} />}
              {tab === "map" && <CorpusMapTab {...shared} />}
              {tab === "sources" && <SourcesTab {...shared} focusId={focus?.evidence_id} jump={nav.jump || 0}
                setFocusId={(id) => go({ ...nav, ...readSource(id) }, { replace: true })} />}
              {tab === "hub" && <HubTab {...shared} />}
              {tab === "board" && <BoardTab {...shared} />}
            </TabBoundary>
          </main>
        </div>
        {!chatOpen && <AskRail tab={tab} news={answered > seen} onOpen={askNow} />}
        {chatOpen && <PaneDivider id="ask" label="Resize the Ask panel" min={320} minOther={480} />}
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
          isKept={shared.isKept}
          onKeep={shared.onKeep}
          onEnlarge={setEnlarged}
          onOpenEvidence={(id) => evidenceById[id] && fromChat(openEvidence)(id)}
          onGoTab={fromChat((id) => openTab(tabId(id)))}
          onClose={() => setChatOpen(false)}
        />
      </div>
      {enlarged && run.views[enlarged] && (
        <ViewDialog view={run.views[enlarged]} evidenceById={evidenceById} isKept={shared.isKept} onKeep={shared.onKeep}
          onOpenEvidence={(id) => { setEnlarged(null); openEvidence(id); }} onClose={() => setEnlarged(null)} />
      )}
      {showTrace && run.traceId && (
        <TracePanel traceId={run.traceId} live={!run.done} onClose={() => setShowTrace(false)} />
      )}
      {guide && <Walkthrough steps={RESULT_STEPS} onClose={() => setGuide(false)} />}
    </div>
  );
}
