import { createContext, useContext, useEffect, useLayoutEffect, useRef, useState } from "react";
import { chatStream } from "../api.js";
import { questionPosition, readerMoved } from "../lib/chatScroll.js";
import { applyStepEvent, closeSteps, fmtSeconds, runningHint, totalSeconds } from "../lib/chatSteps.js";
import { addChatView, addEvidence, chatViews, setChatFact } from "../lib/exploration.js";
import { chatBlocks, copyText, sourceName } from "../lib/chatText.js";
import { splitTerms } from "../lib/glossary.js";
import { TAB_LABEL, tabId } from "../lib/tabs.js";
import { useFitBelow } from "../lib/useFitBelow.js";
import { whereOf, whereRequest } from "../lib/where.js";
import KeepButton from "./KeepButton.jsx";
import Meta from "./Meta.jsx";
import { Term, useNote } from "./Terms.jsx";
import ViewBody from "./ViewBody.jsx";

const CITE = /\[(e\d+(?:\s*,\s*e\d+)*)\]/g;
const plain = (s) => s.replace(/^\s*(?:[*\-•]|\d+[.)])\s+/, "").replace(/\s*\[e\d+(?:\s*,\s*e\d+)*\]/g, "").replaceAll("**", "");
const NO_MSGS = [];
const MAX_MESSAGE = 2000;
const MAX_BOX_PX = 150;
const ABOVE_QUESTION_PX = 14;
const replies = new Map();
const SourcesById = createContext({});

// Chat panel: chat about one exploration, beside every tab (closed until asked for).
// Charts the chat makes are drawn in its reply; "Keep" puts one on My board.
// Threads live in run.chat; each question records where it was asked ("asked
// on …" jumps back there).  The "Looking at" line follows the current tab and
// selection unless pinned.  Answers come from POST /api/chat and cite [eN].
function Panel({ run, userId, tab, context, suggestions, updateRun, sources, onOpenEvidence, onGoTab, onEnlarge, isKept, onKeep, onClose, open, focusAsk }) {
  const [draft, setDraft] = useState(run.chat.draft || "");
  const [pinned, setPinned] = useState(null); // {tab, context}
  const [threadsOpen, setThreadsOpen] = useState(false);
  const panelRef = useRef(null);
  const threadsRef = useRef(null);
  const boxRef = useRef(null);
  const inputRef = useRef(null);
  const placed = useRef(0);
  const readingAt = useRef(null);

  const { threads, cur } = run.chat;
  const thread = threads.find((t) => t.id === cur) || null;
  const msgs = thread?.msgs || NO_MSGS;
  const busy = msgs.some((m) => m.pending);
  const ctx = pinned?.context || context;
  const nSources = run.evidence.filter((e) => e.kind === "passage").length;

  useFitBelow(panelRef, open, "--chat-top");

  useLayoutEffect(() => {
    readingAt.current = null;
  }, [thread?.id]);

  useLayoutEffect(() => {
    if (open && readingAt.current != null) boxRef.current.scrollTop = readingAt.current;
  }, [open]);

  useLayoutEffect(() => {
    if (!open || readingAt.current != null) return;
    const box = boxRef.current;
    const asked = [...box.querySelectorAll(".msg-user")].pop();
    const questionTop = asked
      ? asked.getBoundingClientRect().top - box.getBoundingClientRect().top + box.scrollTop - ABOVE_QUESTION_PX : 0;
    box.scrollTop = questionPosition({ questionTop, scrollHeight: box.scrollHeight, clientHeight: box.clientHeight });
    placed.current = box.scrollTop;
  }, [open, thread?.id, msgs]);

  useLayoutEffect(() => {
    if (!open) return;
    const el = inputRef.current;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, MAX_BOX_PX)}px`;
  }, [open, draft]);

  useEffect(() => {
    if (focusAsk) inputRef.current.focus({ preventScroll: true });
  }, [focusAsk]);

  useEffect(() => {
    if (!threadsOpen) return undefined;
    const close = (e) => !threadsRef.current?.contains(e.target) && !e.target.closest?.(".chat-thread-btn") && setThreadsOpen(false);
    document.addEventListener("mousedown", close);
    return () => document.removeEventListener("mousedown", close);
  }, [threadsOpen]);

  function onScroll() {
    const box = boxRef.current;
    if (!open || !box.clientHeight) return;
    if (readingAt.current != null || readerMoved(placed.current, box)) readingAt.current = box.scrollTop;
  }

  function onKeyDown(e) {
    if (e.key !== "Escape" || !threadsOpen) return;
    setThreadsOpen(false);
    panelRef.current.querySelector(".chat-thread-btn").focus();
  }

  const setChat = (fn) => updateRun((r) => ({ ...r, chat: fn(r.chat) }));
  const editThread = (id, fn) =>
    setChat((c) => ({ ...c, threads: c.threads.map((t) => (t.id === id ? fn(t) : t)) }));

  async function send(text, extraFact = null, retry = false) {
    text = text.trim();
    if (!text || busy) return;
    readingAt.current = null;
    if (text === draft.trim()) {
      setDraft("");
      setChat((c) => ({ ...c, draft: "" }));
    }
    let id = thread?.id;
    let summary = thread?.summary || "";
    let summaryCovers = thread?.summaryCovers || 0;
    if (!id) {
      id = `t${Date.now()}`;
      summary = "";
      summaryCovers = 0;
      setChat((c) => ({ ...c, threads: [...c.threads, { id, title: text.slice(0, 48), msgs: [] }], cur: id }));
    }
    const kept = retry ? msgs.slice(0, -2) : msgs;
    if (retry) editThread(id, (t) => ({ ...t, msgs: t.msgs.slice(0, -2) }));
    const history = kept
      .filter((m, i) => !m.pending && !unfinished(m) && !(m.role === "user" && unfinished(kept[i + 1])))
      .map((m) => ({ role: m.role, text: m.text }));
    const facts = [...(run.chatFacts || []).filter((f) => f.id !== extraFact?.id), ...(extraFact ? [extraFact] : [])];
    const where = pinned?.tab || tab;
    editThread(id, (t) => ({
      ...t,
      msgs: [...t.msgs, { role: "user", text, where, ctx }, { role: "assistant", text: "", pending: true, evidence_ids: [], steps: [], views: [] }],
    }));
    const patchLast = (patch) =>
      editThread(id, (t) => ({ ...t, msgs: t.msgs.map((m, i) => (i === t.msgs.length - 1 ? { ...m, ...patch(m) } : m)) }));
    const controller = new AbortController();
    replies.set(id, controller);
    try {
      await chatStream(
        {
          question: run.question,
          message: text,
          context: ctx,
          history,
          summary,
          summary_covers: summaryCovers,
          evidence: run.evidence.filter((e) => e.kind === "passage"),
          facts: facts.map((f) => ({ question: f.question, answer: f.answer })),
          view_count: chatViews(run).length,
          where: whereRequest(whereOf(run)),
          user_id: userId,
        },
        (ev) => {
          if (ev.event.startsWith("step_")) patchLast((m) => ({ steps: applyStepEvent(m.steps || [], ev) }));
          else if (ev.event === "evidence_added") {
            updateRun((r) => addEvidence(r, ev.items));
            patchLast((m) => ({ newSources: [...(m.newSources || []), ...ev.items.map((e) => e.evidence_id)] }));
          } else if (ev.event === "view_added") {
            updateRun((r) => addChatView(r, ev.view));
            patchLast((m) => ({ views: [...(m.views || []), { view_id: ev.view.view_id, title: ev.view.title }] }));
          } else if (ev.event === "fact_question") {
            patchLast(() => ({ factQ: { id: ev.id, question: ev.question, why: ev.why, options: ev.options || [] } }));
          } else if (ev.event === "summary") {
            editThread(id, (t) => ({ ...t, summary: ev.text, summaryCovers: ev.covers }));
          } else if (ev.event === "delta") patchLast((m) => ({ text: m.text + ev.text }));
          else if (ev.event === "delta_reset") patchLast(() => ({ text: "" }));
          else if (ev.event === "done")
            patchLast((m) => ({ text: ev.answer, evidence_ids: ev.evidence_ids, removed: ev.removed || [], corrected: ev.corrected || [], actions: ev.actions, traceId: ev.trace_id, totalS: ev.total_s, steps: closeSteps(m.steps || []), pending: false }));
          else if (ev.event === "error") patchLast((m) => ({ text: ev.message, error: true, steps: closeSteps(m.steps || []), pending: false }));
        },
        controller.signal
      );
      patchLast((m) => (m.pending ? { text: "The reply stopped before it was finished. Please try again.", error: true, steps: closeSteps(m.steps || []), pending: false } : {}));
    } catch (e) {
      patchLast((m) => ({
        ...(controller.signal.aborted ? { text: m.text.replace(/\[[e\d,\s]*$/, ""), stopped: true } : { text: e.message, error: true }),
        steps: closeSteps(m.steps || []), pending: false,
      }));
    } finally {
      replies.delete(id);
    }
  }

  function answerFact(msgIndex, q, answer) {
    answer = answer.trim();
    if (!answer || busy) return;
    const fact = { id: q.id, question: q.question, answer };
    updateRun((r) => setChatFact(r, fact));
    editThread(thread.id, (t) => ({
      ...t,
      msgs: t.msgs.map((m, i) => (i === msgIndex ? { ...m, factQ: { ...m.factQ, answered: answer } } : m)),
    }));
    send(`${q.question} ${answer}`, fact);
  }

  return (
    <aside ref={panelRef} className="chat" aria-label="Ask about this exploration" hidden={!open} onKeyDown={onKeyDown}>
      <div className="chat-head">
        <button type="button" className="chat-thread-btn" aria-expanded={threadsOpen} onClick={() => setThreadsOpen((o) => !o)} disabled={!threads.length}>
          <span className="chat-title">{thread?.title || "Ask"}</span>
          {threads.length > 0 && <span aria-hidden="true" className="small">▾</span>}
        </button>
        {thread && <button type="button" className="link" onClick={() => setChat((c) => ({ ...c, cur: null }))}>New chat</button>}
        <button type="button" className="icon-btn" aria-label="Close the Ask panel" onClick={onClose}>×</button>
      </div>

      {threadsOpen && (
        <div ref={threadsRef} className="chat-threads">
          <span className="muted">Chats in this exploration</span>
          {threads.map((t) => {
            const n = t.msgs.filter((m) => m.role === "user").length;
            return (
              <button
                key={t.id}
                type="button"
                className={t.id === cur ? "on" : ""}
                onClick={() => {
                  setChat((c) => ({ ...c, cur: t.id }));
                  setThreadsOpen(false);
                }}
              >
                <span className="chat-thread-title">{t.title}</span>
                <Meta className="small muted" items={[
                  `${n} question${n === 1 ? "" : "s"}`,
                  t.msgs[0] && `started on ${TAB_LABEL[tabId(t.msgs[0].where)]}`,
                ]} />
              </button>
            );
          })}
        </div>
      )}

      <div className="chat-ctx">
        <span className="muted small">Looking at</span>
        <span className="chat-ctx-label" title={ctx}>{ctx}</span>
        <button
          type="button"
          className={`chat-pin ${pinned ? "on" : ""}`}
          aria-pressed={!!pinned}
          title={pinned ? "Follow what you look at again" : "Keep asking about this while you browse"}
          onClick={() => setPinned(pinned ? null : { tab, context })}
        >
          {pinned ? "Pinned" : "Pin"}
        </button>
      </div>

      <div ref={boxRef} className="chat-msgs" aria-live="polite" onScroll={onScroll}>
        {!msgs.length && (
          <p className="muted">
            Ask about what you're looking at, or ask for a chart.
            {nSources > 0 ? " Every answer cites your sources." : " Sources are still loading."}
          </p>
        )}
        {msgs.map((m, i) =>
          m.role === "user" ? (
            <div key={i} className="msg-user">
              <div className="bubble">{m.text}</div>
              <button type="button" className="stamp" title="Go back to where this was asked" onClick={() => onGoTab(m.where)}>
                asked on {m.ctx}
              </button>
            </div>
          ) : (
            <div key={i} className={`msg-ai ${m.error ? "error" : ""}`} aria-busy={m.pending ? "true" : undefined}>
              <Steps steps={m.steps || []} pending={m.pending} stopped={m.stopped} totalS={m.totalS} />
              {m.pending && !m.text ? (
                !(m.steps || []).length && <span className="pending"><span className="pulse" /> Starting…</span>
              ) : (
                <>
                  <ChatText text={m.factQ ? "" : m.pending ? m.text.replace(/\[[e\d,\s]*$/, "") : m.text} onOpen={onOpenEvidence} />
                  {m.pending && !m.factQ && <span className="stream-caret" aria-hidden="true" />}
                </>
              )}
              {m.stopped && (
                <div className="small muted chat-stopped">
                  You stopped this reply.{m.text && !m.factQ ? " The text above was not checked against the sources." : ""}
                </div>
              )}
              <CheckNote corrected={m.corrected || []} removed={m.removed || []} />
              {(m.newSources || []).length > 0 && (
                <p className="small muted chat-added">
                  Added {m.newSources.length} new source{m.newSources.length === 1 ? "" : "s"}: {withCitations(`[${m.newSources.join(", ")}]`, onOpenEvidence)}
                </p>
              )}
              {(m.views || []).map((v) => (
                <ChatView key={v.view_id} view={run.views[v.view_id]} {...{ sources, onOpenEvidence, onEnlarge, isKept, onKeep }} />
              ))}
              {m.factQ && <FactCard q={m.factQ} disabled={busy} onAnswer={(a) => answerFact(i, m.factQ, a)} />}
              {m.text && !m.pending && !m.factQ && !unfinished(m) && <CopyButton text={m.text} />}
              {unfinished(m) && i === msgs.length - 1 && msgs[i - 1]?.role === "user" && (
                <button type="button" className="btn tiny chat-retry" disabled={busy} onClick={() => send(msgs[i - 1].text, null, true)}>
                  Try again
                </button>
              )}
            </div>
          )
        )}
      </div>

      <form
        className="chat-input"
        onSubmit={(e) => {
          e.preventDefault();
          send(draft);
        }}
      >
        <div className="chips">
          {suggestions.map((s) => (
            <button key={s} type="button" className="sugg" disabled={busy} onClick={() => send(s)}>{s}</button>
          ))}
        </div>
        <div className="chat-box">
          <label htmlFor="chat-in" className="sr-only">Ask a question</label>
          <textarea
            id="chat-in"
            ref={inputRef}
            rows={1}
            maxLength={MAX_MESSAGE}
            enterKeyHint="send"
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            onBlur={() => setChat((c) => ((c.draft || "") === draft ? c : { ...c, draft }))}
            onKeyDown={(e) => {
              if (e.key !== "Enter" || e.shiftKey || e.nativeEvent.isComposing) return;
              e.preventDefault();
              send(draft);
            }}
            placeholder="Ask a question"
          />
          {busy ? (
            <button type="button" aria-label="Stop the reply" title="Stop the reply" onClick={(e) => e.detail < 2 && replies.get(thread.id)?.abort()}>
              <svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
                <path d="M4 4h16v16H4z" />
              </svg>
            </button>
          ) : (
            <button type="submit" aria-label="Send" disabled={!draft.trim()}>
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4" aria-hidden="true">
                <path d="M5 12h14M13 6l6 6-6 6" />
              </svg>
            </button>
          )}
        </div>
        {draft.length >= MAX_MESSAGE && <p className="small muted" role="status">This is the longest question you can send.</p>}
        <p className="small muted">Not legal advice.</p>
      </form>
    </aside>
  );
}

export default function ChatPanel({ sources, ...props }) {
  return (
    <SourcesById.Provider value={sources}>
      <Panel sources={sources} {...props} />
    </SourcesById.Provider>
  );
}

// A chart or map the chat made, inside its reply.  A map too wide for the panel opens large.
function ChatView({ view, sources, onOpenEvidence, onEnlarge, isKept, onKeep }) {
  const [picked, setPicked] = useState(null);
  if (!view) return null;
  const chart = view.renderer === "vega" || view.kind === "stats_chart";
  return (
    <section className="chat-chart" aria-label={view.title}>
      <b>{view.title}</b>
      {chart && <ViewBody view={view} evidenceById={sources} selected={picked} onSelect={setPicked} onOpen={onOpenEvidence} />}
      {picked && <p className="small">{picked.label}: {withCitations(`[${picked.evidenceIds.join(", ")}]`, onOpenEvidence)}</p>}
      <span className="toggles">
        <KeepButton item={{ type: "view", ref: view.view_id }} isKept={isKept} onKeep={onKeep} />
        <button type="button" className="pill" onClick={() => onEnlarge(view.view_id)}>{chart ? "Enlarge" : "Open"}</button>
      </span>
    </section>
  );
}

function unfinished(m) {
  return !!(m?.error || m?.stopped);
}

function CopyButton({ text }) {
  const byId = useContext(SourcesById);
  const [state, setState] = useState("");
  useEffect(() => {
    if (!state) return undefined;
    const t = setTimeout(() => setState(""), 2000);
    return () => clearTimeout(t);
  }, [state]);
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(copyText(text, byId));
      setState("Copied");
    } catch {
      setState("Couldn't copy");
    }
  };
  return (
    <div className="chat-copy">
      <button type="button" className="link small" onClick={copy}>Copy</button>
      <span className="small muted" role="status">{state}</span>
    </div>
  );
}

function CheckNote({ corrected, removed }) {
  if (!corrected.length && !removed.length) return null;
  const counts = [corrected.length && `${corrected.length} reworded`, removed.length && `${removed.length} removed`];
  return (
    <details className="small muted chat-check">
      <summary>Checked against the sources: {counts.filter(Boolean).join(", ")}</summary>
      {corrected.length > 0 && (
        <>
          <p>Said more than the source, now reworded. The first version was:</p>
          <ul>{corrected.map((c, k) => <li key={k}>{plain(c.before)}</li>)}</ul>
        </>
      )}
      {removed.length > 0 && (
        <>
          <p>Removed, because no source supports it:</p>
          <ul>{removed.map((r, k) => <li key={k}>{plain(r)}</li>)}</ul>
        </>
      )}
    </details>
  );
}

function Steps({ steps, pending, stopped, totalS }) {
  const [, tick] = useState(0);
  useEffect(() => {
    if (!pending) return undefined;
    const t = setInterval(() => tick((n) => n + 1), 1000);
    return () => clearInterval(t);
  }, [pending]);
  if (!steps.length) return null;
  const now = Date.now();
  const list = (
    <ul className="chat-steps" aria-label="What the chat did">
      {steps.map((st) => (
        <li key={st.id} className={`small ${st.done ? "muted" : "running"} ${st.done && !st.ok ? "failed" : ""}`}>
          <span className="step-mark" aria-hidden="true">{st.done ? (st.ok ? "✓" : "–") : <span className="pulse" />}</span>
          <span className="step-msg">
            {st.message}
            {!st.done && st.progress && <span className="step-progress">{st.progress}</span>}
          </span>
          <span className="step-time">{st.done ? fmtSeconds(st.duration_s || 0) : runningHint(st, now)}</span>
        </li>
      ))}
    </ul>
  );
  if (pending) return <div aria-live="off">{list}</div>;
  return (
    <details className="chat-steps-done small muted">
      <summary>{stopped ? "Stopped after" : "Done in"} {fmtSeconds(totalS ?? totalSeconds(steps))}, {steps.length} step{steps.length === 1 ? "" : "s"}</summary>
      {list}
    </details>
  );
}

function FactCard({ q, disabled, onAnswer }) {
  const [text, setText] = useState("");
  if (q.answered) {
    return (
      <div className="fact-card done">
        <span className="lbl">You answered</span>
        <p className="small"><b>{q.question}</b> {q.answered}</p>
      </div>
    );
  }
  return (
    <div className="fact-card" role="group" aria-label="The chat needs one fact">
      <span className="lbl">One question</span>
      <p className="fact-q">{q.question}</p>
      {q.why && <p className="small muted">{q.why}</p>}
      {q.options.length > 0 && (
        <div className="chips">
          {q.options.map((o) => (
            <button key={o} type="button" className="sugg" disabled={disabled} onClick={() => onAnswer(o)}>{o}</button>
          ))}
        </div>
      )}
      <form
        className="fact-form"
        onSubmit={(e) => {
          e.preventDefault();
          onAnswer(text);
        }}
      >
        <label className="sr-only" htmlFor={`fa-${q.id}`}>Your answer</label>
        <input id={`fa-${q.id}`} value={text} onChange={(e) => setText(e.target.value)} placeholder={q.options.length ? "Or type your answer…" : "Your answer…"} />
        <button type="submit" className="btn tiny" disabled={disabled || !text.trim()}>Answer</button>
      </form>
    </div>
  );
}

function ChatText({ text, onOpen }) {
  if (!text) return null;
  const seen = new Set();
  return (
    <div className="chat-text">
      {chatBlocks(text).map((b, k) => {
        if (b.type === "h") return <p key={k}><strong>{b.text}</strong></p>;
        if (b.type === "list") {
          const List = b.ordered ? "ol" : "ul";
          return <List key={k} start={b.ordered ? b.start : undefined}>{b.items.map((it, j) => <li key={j}>{inline(it, onOpen, seen)}</li>)}</List>;
        }
        if (b.type === "table") {
          return (
            <div key={k} className="chat-table" tabIndex={0} role="region" aria-label="Table">
              <table>
                <thead><tr>{b.head.map((c, j) => <th key={j} scope="col">{inline(c, onOpen, seen)}</th>)}</tr></thead>
                <tbody>{b.rows.map((r, i) => <tr key={i}>{r.map((c, j) => <td key={j}>{inline(c, onOpen, seen)}</td>)}</tr>)}</tbody>
              </table>
            </div>
          );
        }
        return <p key={k}>{inline(b.lines.join("\n"), onOpen, seen)}</p>;
      })}
    </div>
  );
}

function inline(text, onOpen, seen) {
  const out = [];
  const re = /\*\*(.+?)\*\*|\*(?!\s)(.+?)\*/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    out.push(...withCitations(text.slice(last, m.index), onOpen, `t${m.index}`, seen));
    out.push(m[1] !== undefined
      ? <strong key={`b${m.index}`}>{withCitations(m[1], onOpen, `bb${m.index}`, seen)}</strong>
      : <em key={`i${m.index}`}>{withCitations(m[2], onOpen, `ii${m.index}`, seen)}</em>);
    last = m.index + m[0].length;
  }
  out.push(...withCitations(text.slice(last), onOpen, "end", seen));
  return out;
}

function Cite({ id, onOpen }) {
  const name = sourceName(useContext(SourcesById)[id]);
  const { ref, at, show, hide } = useNote();
  return (
    <span className="term-wrap" onMouseEnter={show} onMouseLeave={hide}>
      <button ref={ref} type="button" className="cite" aria-label={name ? `${id}: ${name}` : undefined}
        onFocus={show} onBlur={hide} onKeyDown={(e) => e.key === "Escape" && hide()}
        onClick={() => { hide(); onOpen(id); }}>
        {id}
      </button>
      {at && name && <span aria-hidden="true" className="term-note" style={at}>{name}</span>}
    </span>
  );
}

// "text [e3, e5] more" → text with clickable passage ids and legal words explained.
function withCitations(text, onOpen, keyBase = "c", seen = new Set()) {
  const out = [];
  let last = 0;
  const plain = (t) => splitTerms(t, seen).map((p, i) =>
    (typeof p === "string" ? p : <Term key={`${keyBase}-${last}-${i}`} {...p} />));
  for (const m of text.matchAll(CITE)) {
    out.push(...plain(text.slice(last, m.index)));
    out.push(
      <span key={`${keyBase}-${m.index}`} className="cites">
        {m[1].split(",").map((id) => (
          <Cite key={id} id={id.trim()} onOpen={onOpen} />
        ))}
      </span>
    );
    last = m.index + m[0].length;
  }
  out.push(...plain(text.slice(last)));
  return out;
}
