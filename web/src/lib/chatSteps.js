export function applyStepEvent(steps, ev, now = Date.now()) {
  if (ev.event === "step_start") {
    return [...steps, { id: ev.id, kind: ev.kind, message: ev.message, estimate: ev.estimate || null, startedAt: now, done: false }];
  }
  if (ev.event === "step_progress") {
    return steps.map((s) => (s.id === ev.id ? { ...s, progress: ev.text } : s));
  }
  if (ev.event === "step_end") {
    return steps.map((s) => (s.id === ev.id ? { ...s, done: true, duration_s: ev.duration_s, ok: ev.ok !== false } : s));
  }
  return steps;
}

export function closeSteps(steps, now = Date.now()) {
  return steps.map((s) => (s.done ? s : { ...s, done: true, ok: false, duration_s: (now - s.startedAt) / 1000 }));
}

export function fmtSeconds(s) {
  if (s < 1) return "<1 s";
  if (s < 60) return `${Math.round(s)} s`;
  const m = Math.floor(s / 60);
  const r = Math.round(s - m * 60);
  return r ? `${m} min ${r} s` : `${m} min`;
}

export function rangeText(e) {
  if (e.low_s < 1) return `under ${fmtSeconds(Math.max(1, e.high_s))}`;
  return `${fmtSeconds(e.low_s)}–${fmtSeconds(e.high_s)}`;
}

export function runningHint(step, now = Date.now()) {
  const elapsed = (now - step.startedAt) / 1000;
  const e = step.estimate;
  if (!e) return fmtSeconds(elapsed);
  if (elapsed > Math.max(1, e.high_s)) return `${fmtSeconds(elapsed)}, taking longer than usual (${rangeText(e)})`;
  const left = Math.max(0, e.median_s - elapsed);
  const usual = `usually ${rangeText(e)}`;
  return left >= 1 ? `${fmtSeconds(elapsed)}, about ${fmtSeconds(left)} left (${usual})` : `${fmtSeconds(elapsed)}, ${usual}`;
}

export function totalSeconds(steps) {
  if (!steps.length) return 0;
  const start = Math.min(...steps.map((s) => s.startedAt));
  const end = Math.max(...steps.map((s) => s.startedAt + (s.duration_s || 0) * 1000));
  return (end - start) / 1000;
}
