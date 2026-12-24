import { withReachableStrong } from "./cases.js";
import { closeSteps } from "./chatSteps.js";
import { EMPTY_RUN, applyEvent } from "./exploration.js";

export const STOPPED_RUN =
  "The page was reloaded before this exploration was finished, so some parts are missing. Ask the question again to get all of them.";
export const STOPPED_REPLY = "The page was reloaded before this reply was finished. Please try again.";

const keyFor = (userId) => `legalrag.runs.${userId}`;

export function sessionArea() {
  try {
    return window.sessionStorage;
  } catch {
    return null;
  }
}

export function settleRun(saved) {
  const run = withReachableStrong({ ...EMPTY_RUN, ...saved });
  const threads = run.chat.threads.map((t) => ({
    ...t,
    msgs: t.msgs.map((m) =>
      m.pending ? { ...m, text: STOPPED_REPLY, error: true, pending: false, steps: closeSteps(m.steps || []) } : m
    ),
  }));
  const settled = { ...run, chat: { ...run.chat, threads } };
  return run.done ? settled : applyEvent(settled, { event: "error", message: STOPPED_RUN });
}

export function readRuns(area, userId) {
  try {
    const saved = JSON.parse(area.getItem(keyFor(userId)) || "[]");
    return Array.isArray(saved) ? saved.map(settleRun) : [];
  } catch {
    return [];
  }
}

export function writeRuns(area, userId, runs, keepId = null) {
  if (!area) return 0;
  let kept = runs;
  while (kept.length) {
    try {
      area.setItem(keyFor(userId), JSON.stringify(kept));
      return kept.length;
    } catch {
      const drop = Math.max(0, kept.findIndex((r) => r.id !== keepId));
      kept = kept.filter((_, i) => i !== drop);
    }
  }
  forgetRuns(area, userId);
  return 0;
}

export function forgetRuns(area, userId) {
  try {
    area.removeItem(keyFor(userId));
  } catch {
    return;
  }
}
