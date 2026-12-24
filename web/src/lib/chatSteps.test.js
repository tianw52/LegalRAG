import { test } from "node:test";
import assert from "node:assert/strict";
import { applyStepEvent, closeSteps, fmtSeconds, rangeText, runningHint, totalSeconds } from "./chatSteps.js";

const est = { median_s: 20, low_s: 15, high_s: 30, n: 40 };

test("start and end events build the step list", () => {
  let steps = applyStepEvent([], { event: "step_start", id: "s1", kind: "search_more", message: "Searching again", estimate: est }, 1000);
  assert.equal(steps.length, 1);
  assert.equal(steps[0].done, false);
  steps = applyStepEvent(steps, { event: "step_end", id: "s1", duration_s: 18.2, ok: true }, 19200);
  assert.deepEqual([steps[0].done, steps[0].duration_s, steps[0].ok], [true, 18.2, true]);
  assert.equal(applyStepEvent(steps, { event: "delta", text: "x" }), steps);
});

test("progress of a long step shows its latest text", () => {
  let steps = applyStepEvent([], { event: "step_start", id: "s1", kind: "make_graph", message: "Building a map" }, 0);
  steps = applyStepEvent(steps, { event: "step_progress", id: "s1", text: "1 part so far: Notice" });
  steps = applyStepEvent(steps, { event: "step_progress", id: "s1", text: "2 parts so far: Damages" });
  assert.equal(steps[0].progress, "2 parts so far: Damages");
  assert.equal(steps[0].done, false);
});

test("running hint counts down from the usual time", () => {
  const step = { startedAt: 0, estimate: est };
  assert.equal(runningHint(step, 5000), "5 s, about 15 s left (usually 15 s–30 s)");
  assert.equal(runningHint(step, 25000), "25 s, usually 15 s–30 s");
  assert.match(runningHint(step, 40000), /taking longer than usual/);
  assert.equal(runningHint({ startedAt: 0, estimate: null }, 3000), "3 s");
});

test("open steps are closed when the reply ends", () => {
  const steps = closeSteps([{ id: "s1", startedAt: 0, done: false }, { id: "s2", startedAt: 0, done: true, duration_s: 1, ok: true }], 4000);
  assert.deepEqual(steps.map((s) => s.ok), [false, true]);
  assert.equal(steps[0].duration_s, 4);
});

test("seconds format and total time", () => {
  assert.equal(fmtSeconds(0.4), "<1 s");
  assert.equal(fmtSeconds(75), "1 min 15 s");
  assert.equal(totalSeconds([{ startedAt: 0, duration_s: 2 }, { startedAt: 1000, duration_s: 5 }]), 6);
});

test("short steps read 'under N s', not '<1 s–3 s'", () => {
  const step = { startedAt: 0, estimate: { median_s: 0.6, low_s: 0.2, high_s: 3.1, n: 30 } };
  assert.equal(runningHint(step, 400), "<1 s, usually under 3 s");
  assert.equal(rangeText({ low_s: 0.1, high_s: 0.4 }), "under 1 s");
  assert.equal(rangeText({ low_s: 15, high_s: 30 }), "15 s–30 s");
});
