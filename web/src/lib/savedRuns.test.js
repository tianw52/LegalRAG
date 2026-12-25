import assert from "node:assert/strict";
import test from "node:test";
import { newRun } from "./exploration.js";
import { whereFor } from "./where.js";
import { STOPPED_REPLY, STOPPED_RUN, forgetRuns, readRuns, writeRuns } from "./savedRuns.js";

function area(limit = Infinity) {
  const data = new Map();
  return {
    getItem: (k) => data.get(k) ?? null,
    setItem: (k, v) => {
      if (v.length > limit) throw new Error("QuotaExceededError");
      data.set(k, v);
    },
    removeItem: (k) => data.delete(k),
    size: () => data.size,
  };
}
const run = (id, extra) => ({ ...newRun(`Question ${id}`, whereFor("BC")), id, done: true, ...extra });

test("a finished exploration comes back as it was, for its own user only", () => {
  const a = area();
  const saved = run("1", { answers: { f1: "no" }, filter: { relevance: "strong" } });
  assert.equal(writeRuns(a, "ann", [saved]), 1);
  assert.deepEqual(readRuns(a, "ann"), [saved]);
  assert.deepEqual(readRuns(a, "bob"), []);
  forgetRuns(a, "ann");
  assert.deepEqual(readRuns(a, "ann"), []);
});

test("a saved exploration whose strong line no case could reach gets one it can", () => {
  const a = area();
  const view = (strong) => ({
    case_landscape: { spec: {
      relevance_bands: { strong, related: 0.6 },
      documents: [{ doc_id: "a", relevance: 1, band: "related" }, { doc_id: "b", relevance: 0.7, band: "related" }, { doc_id: "c", relevance: 0.1, band: "weak" }],
    } },
  });
  writeRuns(a, "ann", [run("1", { views: view(1.03) }), run("2", { views: view(0.9) })]);
  const [old, fine] = readRuns(a, "ann");
  assert.deepEqual(old.views.case_landscape.spec.relevance_bands, { strong: 0.8, related: 0.6 });
  assert.deepEqual(old.views.case_landscape.spec.documents.map((d) => d.band), ["strong", "related", "weak"]);
  assert.deepEqual(fine.views, view(0.9));
});

test("an exploration or a reply cut off by a reload does not stay 'running'", () => {
  const a = area();
  const msgs = [{ role: "user", text: "Why?" }, { role: "assistant", text: "Bec", pending: true, steps: [{ id: "s", startedAt: 0 }] }];
  writeRuns(a, "ann", [run("1", { done: false, chat: { threads: [{ id: "t", msgs }], cur: "t" } })]);
  const [back] = readRuns(a, "ann");
  assert.equal(back.done, true);
  assert.deepEqual(back.errors, [STOPPED_RUN]);
  const reply = back.chat.threads[0].msgs[1];
  assert.deepEqual([reply.text, reply.error, reply.pending, reply.steps[0].done], [STOPPED_REPLY, true, false, true]);
});

test("when the browser has no room, the oldest go first and the open one stays", () => {
  const one = JSON.stringify([run("1")]).length;
  const a = area(one * 2 + 10);
  assert.equal(writeRuns(a, "ann", [run("1"), run("2"), run("3")], "1"), 2);
  assert.deepEqual(readRuns(a, "ann").map((r) => r.id), ["1", "3"]);
  const tiny = area(5);
  assert.equal(writeRuns(tiny, "ann", [run("1")], "1"), 0);
  assert.equal(tiny.size(), 0);
});

test("blocked storage or broken data gives an empty list", () => {
  assert.deepEqual(readRuns(null, "ann"), []);
  assert.equal(writeRuns(null, "ann", [run("1")]), 0);
  forgetRuns(null, "ann");
  const a = area();
  a.setItem("legalrag.runs.ann", "{broken");
  assert.deepEqual(readRuns(a, "ann"), []);
  a.setItem("legalrag.runs.ann", '{"a":1}');
  assert.deepEqual(readRuns(a, "ann"), []);
});
