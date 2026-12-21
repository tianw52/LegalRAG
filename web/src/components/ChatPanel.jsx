import { useEffect, useRef, useState } from "react";
import { chatStream } from "../api.js";
import { addChatView, addEvidence, chatViews, setChatFact } from "../lib/exploration.js";
import { TAB_LABEL } from "../lib/tabs.js";
import Meta from "./Meta.jsx";

const CITE = /\[(e\d+(?:\s*,\s*e\d+)*)\]/g;

// Chat panel: chat about one exploration, beside every tab (open by default).
// Threads live in run.chat; each question records where it was asked ("asked
// on …" jumps back there).  The "Looking at" line follows the current tab and
// selection unless pinned.  Answers come from POST /api/chat and cite [eN].
// The chat can act before answering (legalrag/explore/chat_agent.py): search
// again (new sources join the run), ask one fact (answer card here; answers
// are kept in run.chatFacts), build a graph or count cases (shown in the
// "From chat" tab).  Each action shows as a step line in the reply.
export default function ChatPanel({ run, userId, tab, context, suggestions, updateRun, onOpenEvidence, onGoTab, onOpenView, onClose }) {
  const [draft, setDraft] = useState("");
  const [pinned, setPinned] = useState(null); // {tab, context}
  const [threadsOpen, setThreadsOpen] = useState(false);
  const endRef = useRef(null);

  const { threads, cur } = run.chat;
  const thread = threads.find((t) => t.id === cur) || null;
  const msgs = thread?.msgs || [];
  const busy = msgs.some((m) => m.pending);
  const ctx = pinned?.context || context;
  const nSources = run.evidence.filter((e) => e.kind === "passage").length;

  useEffect(() => {
    endRef.current?.scrollIntoView({ block: "end" });
  }, [msgs.length, msgs[msgs.length - 1]?.text]);

  const setChat = (fn) => updateRun((r) => ({ ...r, chat: fn(r.chat) }));
  const editThread = (id, fn) =>
    setChat((c) => ({ ...c, threads: c.threads.map((t) => (t.id === id ? fn(t) : t)) }));

  async function send(text, extraFact = null, retry = false) {
    text = text.trim();
    if (!text || busy) return;
    setDraft("");
    let id = thread?.id;
    let summary = thread?.summary || "";
    let summaryCovers = thread?.summaryCovers || 0;
    if (!id) {
      id = `t${Date.now()}`;
      summary = "";
      summaryCovers = 0;
      setChat((c) => ({ threads: [...c.threads, { id, title: text.slice(0, 48), msgs: [] }], cur: id }));
    }
    // retry: drop the failed question + error reply, then ask again
    const kept = retry ? msgs.slice(0, -2) : msgs;
    if (retry) editThread(id, (t) => ({ ...t, msgs: t.msgs.slice(0, -2) }));
    const history = kept
      .filter((m, i) => !m.pending && !m.error && !(m.role === "user" && kept[i + 1]?.error))
      .map((m) => ({ role: m.role, text: m.text }));
    const facts = [...(run.chatFacts || []).filter((f) => f.id !== extraFact?.id), ...(extraFact ? [extraFact] : [])];
    const where = pinned?.tab || tab;
    editThread(id, (t) => ({
      ...t,
      msgs: [...t.msgs, { role: "user", text, where, ctx }, { role: "assistant", text: "", pending: true, evidence_ids: [], steps: [], views: [] }],
    }));
    const patchLast = (patch) =>
      editThread(id, (t) => ({ ...t, msgs: t.msgs.map((m, i) => (i === t.msgs.length - 1 ? { ...m, ...patch(m) } : m)) }));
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
          scope: run.scope === "all" ? "all" : "profile",
          user_id: userId,
        },
        (ev) => {
          if (ev.event === "tool_status") patchLast((m) => ({ steps: [...(m.steps || []), { tool: ev.tool, message: ev.message }] }));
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
            patchLast(() => ({ text: ev.answer, evidence_ids: ev.evidence_ids, removed: ev.removed || [], actions: ev.actions, traceId: ev.trace_id, pending: false }));
          else if (ev.event === "error") patchLast(() => ({ text: ev.message, error: true, pending: false }));
        }
      );
    } catch (e) {
      patchLast(() => ({ text: e.message, error: true, pending: false }));
    }
  }

  // Answer to a fact question: kept in run.chatFacts (sent with every message,
  // listed on the What-if tab), then sent as the next message.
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
    <aside className="chat" aria-label="Ask about this exploration">
      <div className="chat-head">
        <button type="button" className="chat-thread-btn" aria-expanded={threadsOpen} onClick={() => setThreadsOpen((o) => !o)} disabled={!threads.length}>
          <span className="chat-title">{thread?.title || "New thread"}</span>
          {threads.length > 0 && <span aria-hidden="true" className="small">▾</span>}
        </button>
        <button type="button" className="btn ghost tiny" onClick={() => setChat((c) => ({ ...c, cur: null }))}>+ New</button>
        <button type="button" className="icon-btn" aria-label="Close the Ask panel" onClick={onClose}>×</button>
      </div>

      {threadsOpen && (
        <div className="chat-threads">
          <span className="lbl">Threads in this exploration</span>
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
                  t.msgs[0] && `started on ${TAB_LABEL[t.msgs[0].where]}`,
                ]} />
              </button>
            );
          })}
        </div>
      )}

      <div className="chat-ctx">
        <span className="lbl">Looking at</span>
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

      <div className="chat-msgs" aria-live="polite">
        {!msgs.length && (
          <p className="small muted">
            Ask anything about what you're looking at. The chat can search again, ask you one fact, compare cases or count them.
            {nSources > 0 ? ` Answers cite this exploration's ${nSources} sources.` : " Sources are still loading."}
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
            <div key={i} className={`msg-ai ${m.error ? "error" : ""}`}>
              {(m.steps || []).length > 0 && (
                <ul className="chat-steps" aria-label="What the chat did">
                  {m.steps.map((st, k) => (
                    <li key={k} className="small muted">{st.message}</li>
                  ))}
                </ul>
              )}
              {m.pending && !m.text ? (
                <span className="pending"><span className="pulse" /> {(m.steps || []).length ? "Working…" : "Reading the passages…"}</span>
              ) : (
                <>
                  {/* while streaming: hide a half-written citation ("[e1") until it closes */}
                  <ChatText text={m.factQ ? "" : m.pending ? m.text.replace(/\[[e\d,\s]*$/, "") : m.text} onOpen={onOpenEvidence} />
                  {m.pending && !m.factQ && <span className="stream-caret" aria-hidden="true" />}
                </>
              )}
              {(m.removed || []).length > 0 && (
                <details className="small muted chat-removed">
                  <summary>
                    Removed {m.removed.length} statement{m.removed.length === 1 ? "" : "s"} the sources do not support
                  </summary>
                  <ul>{m.removed.map((r, k) => <li key={k}>{r.replace(/\s*\[e\d+(?:\s*,\s*e\d+)*\]/g, "")}</li>)}</ul>
                </details>
              )}
              {(m.newSources || []).length > 0 && (
                <p className="small muted chat-added">
                  Added {m.newSources.length} new source{m.newSources.length === 1 ? "" : "s"}: {withCitations(`[${m.newSources.join(", ")}]`, onOpenEvidence)}
                </p>
              )}
              {(m.views || []).map((v) => (
                <button key={v.view_id} type="button" className="chat-view-btn" onClick={() => onOpenView(v.view_id)}>
                  Open graph: {v.title} →
                </button>
              ))}
              {m.factQ && <FactCard q={m.factQ} disabled={busy} onAnswer={(a) => answerFact(i, m.factQ, a)} />}
              {m.error && i === msgs.length - 1 && msgs[i - 1]?.role === "user" && (
                <button type="button" className="btn tiny chat-retry" disabled={busy} onClick={() => send(msgs[i - 1].text, null, true)}>
                  Try again
                </button>
              )}
            </div>
          )
        )}
        <div ref={endRef} />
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
          <input id="chat-in" value={draft} onChange={(e) => setDraft(e.target.value)} placeholder="Ask about this exploration…" />
          <button type="submit" aria-label="Send" disabled={busy || !draft.trim()}>
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4" aria-hidden="true">
              <path d="M5 12h14M13 6l6 6-6 6" />
            </svg>
          </button>
        </div>
        <Meta className="small muted" items={["Answers use only this exploration's sources", "Not legal advice"]} />
      </form>
    </aside>
  );
}

// One fact question from the chat: answer buttons (if any) or a short text box.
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

// Minimal markdown for answers: paragraphs, "* "/"- "/"1. " lists, **bold**, *italic*; citations stay buttons.
// Built from React text nodes only (no HTML injection).
function ChatText({ text, onOpen }) {
  if (!text) return null;
  const blocks = [];
  for (const line of text.split("\n")) {
    const bullet = line.match(/^\s*(?:[*\-•]|\d+[.)])\s+(.*)$/);
    const ordered = /^\s*\d+[.)]\s/.test(line);
    const last = blocks[blocks.length - 1];
    if (bullet) {
      if (last && last.type === "list" && last.ordered === ordered) last.items.push(bullet[1]);
      else blocks.push({ type: "list", ordered, items: [bullet[1]] });
    } else if (!line.trim()) {
      blocks.push({ type: "gap" });
    } else if (last && last.type === "p") {
      last.lines.push(line);
    } else {
      blocks.push({ type: "p", lines: [line] });
    }
  }
  return (
    <div className="chat-text">
      {blocks.map((b, k) => {
        if (b.type === "gap") return null;
        if (b.type === "list") {
          const List = b.ordered ? "ol" : "ul";
          return <List key={k}>{b.items.map((it, j) => <li key={j}>{inline(it, onOpen)}</li>)}</List>;
        }
        return <p key={k}>{inline(b.lines.join("\n"), onOpen)}</p>;
      })}
    </div>
  );
}

function inline(text, onOpen) {
  // **bold** and *italic* first, then citations inside each plain piece
  const out = [];
  const re = /\*\*(.+?)\*\*|\*(?!\s)(.+?)\*/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    out.push(...withCitations(text.slice(last, m.index), onOpen, `t${m.index}`));
    out.push(m[1] !== undefined
      ? <strong key={`b${m.index}`}>{withCitations(m[1], onOpen, `bb${m.index}`)}</strong>
      : <em key={`i${m.index}`}>{withCitations(m[2], onOpen, `ii${m.index}`)}</em>);
    last = m.index + m[0].length;
  }
  out.push(...withCitations(text.slice(last), onOpen, "end"));
  return out;
}

// "text [e3, e5] more" → text with clickable passage ids.
function withCitations(text, onOpen, keyBase = "c") {
  const out = [];
  let last = 0;
  for (const m of text.matchAll(CITE)) {
    out.push(text.slice(last, m.index));
    out.push(
      <span key={`${keyBase}-${m.index}`} className="cites">
        {m[1].split(",").map((id) => (
          <button key={id} type="button" className="cite" onClick={() => onOpen(id.trim())}>{id.trim()}</button>
        ))}
      </span>
    );
    last = m.index + m[0].length;
  }
  out.push(text.slice(last));
  return out;
}
