// Thin client for the FastAPI backend (legalrag/api/app.py).
// In dev, Vite proxies /api → http://127.0.0.1:8000 (vite.config.js).
const BASE = import.meta.env.VITE_API_BASE || "";

async function request(path, options = {}) {
  const res = await fetch(BASE + path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      detail = (await res.json()).detail || detail;
    } catch {
      /* non-JSON error body */
    }
    throw new Error(`${res.status}: ${detail}`);
  }
  return res.json();
}

export const api = {
  health: () => request("/api/health"),
  options: () => request("/api/options"),
  login: (display_name) =>
    request("/api/login", { method: "POST", body: JSON.stringify({ display_name }) }),
  getProfile: (userId) => request(`/api/profile/${encodeURIComponent(userId)}`),
  saveProfile: (userId, update) =>
    request(`/api/profile/${encodeURIComponent(userId)}`, {
      method: "PUT",
      body: JSON.stringify(update),
    }),
  examples: (province) => request(`/api/examples?province=${encodeURIComponent(province || "")}`),
  demo: (queryId) => request(`/api/demos/${queryId}`),
  document: (docId, q) =>
    request(`/api/document/${encodeURIComponent(docId)}${q ? `?q=${encodeURIComponent(q)}` : ""}`),
  similarCases: (docId) => request(`/api/document/${encodeURIComponent(docId)}/similar`),
  corpusMap: () => request("/api/corpus_map"),
  locateQuestion: (q) => request(`/api/corpus_map/locate?q=${encodeURIComponent(q)}`),
  passageSimilarity: (query, chunkIds) =>
    request("/api/passage_similarity", { method: "POST", body: JSON.stringify({ query, chunk_ids: chunkIds }) }),
  traces: (limit = 20) => request(`/api/traces?limit=${limit}`),
  trace: (traceId) => request(`/api/traces/${encodeURIComponent(traceId)}`),
};

// POST a JSON body; the response is NDJSON (one event object per line).
async function ndjson(path, body, onEvent, signal) {
  const res = await fetch(BASE + path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
  if (!res.ok || !res.body) throw new Error(`${res.status}: ${res.statusText}`);

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let nl;
    while ((nl = buffer.indexOf("\n")) >= 0) {
      const line = buffer.slice(0, nl).trim();
      buffer = buffer.slice(nl + 1);
      if (line) onEvent(JSON.parse(line));
    }
  }
  if (buffer.trim()) onEvent(JSON.parse(buffer));
}

// Exploration events (legalrag/explore/engine.py).
export function exploreStream({ question, userId, scope }, onEvent, signal) {
  return ndjson("/api/explore", { question, user_id: userId, scope }, onEvent, signal);
}

// Ask panel: action events, then {event: "delta", text} … {event: "done", answer, evidence_ids, removed, corrected}; full list in legalrag/explore/chat.py.
export function chatStream(body, onEvent, signal) {
  return ndjson("/api/chat", body, onEvent, signal);
}
