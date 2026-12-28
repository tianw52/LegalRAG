import { useCallback, useEffect, useRef, useState } from "react";
import { api, exploreStream } from "../api.js";
import { applyEvent, demoRun, newRun } from "./exploration.js";
import { whereRequest } from "./where.js";
import { forgetRuns, readRuns, sessionArea, writeRuns } from "./savedRuns.js";

const SAVE_AFTER_MS = 400;

// Session state for explorations: the list of runs (newest last), the active
// one, explore() which streams POST /api/explore into a new run, openDemo()
// which replays a precomputed example, and updateRun() for per-run UI state
// (fact answers, Ask-panel threads).  Starting a new exploration aborts the
// previous stream (the server then cancels its LLM calls).
export function useExplorations(userId = null, activeId = null) {
  const [runs, setRuns] = useState([]);
  const [owner, setOwner] = useState(null);
  const abortRef = useRef(null);

  if (owner !== userId) {
    setOwner(userId);
    setRuns(userId ? readRuns(sessionArea(), userId) : []);
  }

  useEffect(() => {
    if (!owner) return undefined;
    const save = () => writeRuns(sessionArea(), owner, runs, activeId);
    const timer = setTimeout(save, SAVE_AFTER_MS);
    window.addEventListener("pagehide", save);
    return () => {
      clearTimeout(timer);
      window.removeEventListener("pagehide", save);
    };
  }, [owner, runs, activeId]);

  const updateRun = useCallback(
    (id, fn) => setRuns((rs) => rs.map((r) => (r.id === id ? fn(r) : r))),
    []
  );

  const explore = useCallback(
    (question, where) => {
      abortRef.current?.abort();
      const controller = new AbortController();
      abortRef.current = controller;
      const run = newRun(question, where);
      setRuns((rs) => [...rs, run]);
      exploreStream(
        { question, userId, where: whereRequest(where) },
        (ev) => updateRun(run.id, (r) => applyEvent(r, ev)),
        controller.signal
      ).catch((e) => {
        if (e.name !== "AbortError") updateRun(run.id, (r) => applyEvent(r, { event: "error", message: e.message }));
      });
      return run.id;
    },
    [userId, updateRun]
  );

  // Precomputed example: reuse an already-open copy, else fetch and replay it.
  const openDemo = useCallback(
    async (queryId) => {
      const open = runs.find((r) => r.demo?.queryId === queryId);
      if (open) return open.id;
      const run = demoRun(await api.demo(queryId));
      setRuns((rs) => [...rs, run]);
      return run.id;
    },
    [runs]
  );

  const closeRun = useCallback((id) => setRuns((rs) => rs.filter((r) => r.id !== id)), []);

  const forget = useCallback(() => {
    abortRef.current?.abort();
    forgetRuns(sessionArea(), userId);
  }, [userId]);

  const active = runs.find((r) => r.id === activeId) || null;
  return { runs, active, explore, openDemo, closeRun, updateRun, forget };
}
