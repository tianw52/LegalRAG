import assert from "node:assert/strict";
import test from "node:test";
import { cleanDetail, cleanLabel, cleanSpec, goTo, leftOut, numbered, onePath, outline, ownAnswers, sourcesOf, splitDetail, stepCount, stepSources, steps } from "./outline.js";

const q = (id, parent, edge, label = id, evidence_ids = ["e1"]) => ({ id, parent, label, edge_label: edge, node_type: "question", evidence_ids });
const r = (id, parent, edge, evidence_ids = ["e1"]) => ({ ...q(id, parent, edge, id, evidence_ids), node_type: "outcome" });
const flat = (n) => [[n.item.id, n.answer], ...n.children.flatMap(flat)];

test("labels that follow the schema are kept; the root's own label is ignored", () => {
  const items = [q("a", null, "Yes"), q("b", "a", "Yes"), r("no", "a", "No"), r("end", "b", "Yes")];
  assert.equal(ownAnswers(items), false);
  assert.deepEqual(flat(outline(items)[0]), [["a", null], ["b", "Yes"], ["end", "Yes"], ["no", "No"]]);
});

test("answers written on the question itself move to the step after it", () => {
  const items = [q("integrated", null, "Yes"), q("control", "integrated", "No"), r("employee", "control", null)];
  assert.equal(ownAnswers(items), true);
  assert.deepEqual(flat(outline(items)[0]), [["integrated", null], ["control", "Yes"], ["employee", "No"]]);
});

test("a question repeated for its other answer is folded into the first one", () => {
  const items = [q("n1", null, "Yes", "Red light?"), q("n2", "n1", "Yes", "Cause?"), r("liable", "n2", null),
    q("n5", "n1", "No", "Red light?", []), r("depends", "n5", null)];
  assert.deepEqual(flat(outline(items)[0]), [["n1", null], ["n2", "Yes"], ["liable", "Yes"], ["depends", "No"]]);
});

test("an answer that leads to two items is not shown, since it does not tell them apart", () => {
  const items = [q("a", null, null), r("x", "a", "Yes"), r("y", "a", "Yes"), r("z", "a", "No")];
  assert.deepEqual(flat(outline(items)[0]).slice(1), [["x", null], ["y", null], ["z", "No"]]);
});

test("a question without a source stays when something with a source hangs under it", () => {
  const items = [q("contract", null, null), q("notice", "contract", "Yes", "notice", []), r("dismissed", "notice", "No"), r("bare", "contract", "No", [])];
  assert.deepEqual(flat(outline(items)[0]), [["contract", null], ["notice", "Yes"], ["dismissed", "No"]]);
  assert.equal(leftOut(items), 1);
});

test("a chain reads as steps with results under them; a fork becomes branches", () => {
  const items = [q("a", null, null), q("b", "a", "Yes"), r("stop", "a", "No"), q("c", "b", "Yes"), q("d", "b", "No"), r("x", "c", "Yes"), r("y", "d", "Yes")];
  const roots = outline(items);
  const s = steps(roots[0]);
  assert.deepEqual(s.map((x) => [x.node.item.id, x.results.map((n) => n.item.id), x.branches.map((n) => n.item.id)]),
    [["a", ["stop"], []], ["b", [], ["c", "d"]]]);
  assert.equal(onePath(roots), false);
  assert.equal(onePath(outline([q("a", null, null), q("b", "a", "Yes")])), true);
});

test("a factor shows what each answer points to, and the list goes on either way", () => {
  const items = [q("a", null, null), r("a_yes", "a", "Yes"), r("a_no", "a", "No"), q("b", "a", "Either way"), r("b_yes", "b", "Yes"), r("b_no", "b", "No")];
  assert.deepEqual(steps(outline(items)[0]).map((x) => [x.node.item.id, x.results.map((n) => n.answer), x.factor]),
    [["a", ["Yes", "No"], true], ["b", ["Yes", "No"], false]]);
  const one = [q("a", null, null), r("a_yes", "a", "Yes"), r("a_no", "a", "No", []), q("b", "a", "Either way")];
  assert.equal(steps(outline(one)[0])[0].factor, true);
});

test("step numbers never repeat, also in branches, and a step can be found by its question", () => {
  const items = [q("a", null, null), q("b", "a", "Yes"), q("c", "b", "Yes"), r("x", "c", "Yes"), q("d", "a", "No"), r("y", "d", "Yes")];
  const { lists, places } = numbered(outline(items));
  assert.deepEqual(lists[0].map((s) => s.n), [1]);
  assert.deepEqual(lists[0][0].branches.map((b) => b.steps.map((s) => [s.node.item.id, s.n])), [[["b", 2], ["c", 3]], [["d", 4]]]);
  assert.equal(stepCount(lists[0]), 4);
  assert.deepEqual(places.get("c"), { n: 3, id: "c", label: "c", inside: ["b"] });
  assert.equal(goTo({ label: "It fails.", detail: "Too late. Then go to the question: c" }, places).n, 3);
  assert.equal(goTo({ label: "Go to the question: d" }, places).only, true);
  assert.equal(goTo({ label: "It fails.", detail: "Then go to the question: unknown" }, places), null);
  assert.equal(goTo({ label: "It fails." }, undefined), null);
});

test("what an answer means moves to the step it leads to; text without such a step stays", () => {
  const text = "Land with a fence. With yes: It may be an offence. With no: The Act does not apply.";
  assert.deepEqual(splitDetail(text, ["Yes", "No"]), { text: "Land with a fence.", meanings: { Yes: "It may be an offence.", No: "The Act does not apply." } });
  assert.deepEqual(splitDetail(text, ["No"]), { text: "Land with a fence. With yes: It may be an offence.", meanings: { No: "The Act does not apply." } });
  assert.deepEqual(splitDetail("Too late. Then go to the question: Why?", [], true), { text: "Too late.", meanings: {} });
  assert.equal(splitDetail("Too late. Then go to the question: Why?").text, "Too late. Then go to the question: Why?");
});

test("passages are listed under the source they come from", () => {
  const ev = {
    e1: { doc_id: "A", case_name: "R. v. Houle", citation: "2022 BCSC 1061", court: "Supreme Court of British Columbia" },
    e2: { doc_id: "T", case_name: "Trespass Act", citation: "Trespass Act, RSBC 1996, c 462" },
    e3: { doc_id: "A", case_name: "R. v. Houle", citation: "2022 BCSC 1061" }, q: { kind: "question" },
  };
  assert.deepEqual(sourcesOf(["e1", "e2", "e3", "q", "gone"], ev).map((s) => [s.name, s.about, s.ids, s.question]), [
    ["R. v. Houle", "2022 BCSC 1061", ["e1", "e3"], false],
    ["Trespass Act", "RSBC 1996, c 462", ["e2"], false], ["q", "", ["q"], true]]);
  assert.deepEqual(sourcesOf(null), []);
});

test("a step lists each source once and says when only one answer uses it", () => {
  const ev = Object.fromEntries(["A", "B", "C"].map((d, i) => [`e${i + 1}`, { doc_id: d, case_name: d, citation: `c${d}` }]));
  ev.e4 = { ...ev.e1 };
  const node = (answer, evidence_ids) => ({ answer, item: { evidence_ids } });
  const list = (question, ...results) => stepSources(question, results, ev).map((s) => [s.name, s.ids[0], s.only || null]);
  assert.deepEqual(list(node(null, ["e1"]), node("Yes", ["e4"]), node("No", ["e2", "e1"])), [["A", "e1", null], ["B", "e2", "If no"]]);
  assert.deepEqual(list(node(null, []), node("Yes", ["e3"]), node("No", ["e3"])), [["C", "e3", null]]);
  assert.deepEqual(list(node(null, ["e1"]), node(null, ["e2"])), [["A", "e1", null], ["B", "e2", null]]);
});

test("labels and details lose what the outline shows beside them", () => {
  assert.equal(cleanLabel("Conditions: Employee status"), "Employee status");
  assert.equal(cleanDetail("A key factor [e1], [e3] and more [e7]."), "A key factor and more.");
  assert.equal(cleanDetail("Courts look at the substance [e24, e26]."), "Courts look at the substance.");
});

test("a sentence that leans on an id gets the case's name", () => {
  const ev = { e3: { case_name: "R v Hilbach" }, e4: { case_name: "R v Jin" } };
  assert.equal(cleanDetail("Allowed, as seen in [e3].", ev), "Allowed, as seen in R v Hilbach.");
  assert.equal(cleanDetail("In [e3], [e4], the court agreed.", ev), "In R v Hilbach and R v Jin, the court agreed.");
  assert.equal(cleanDetail("As in [e9].", ev), "As in the cited source.");
  assert.equal(cleanDetail("See Dagenais v. CBC Corp. [e3].", ev), "See Dagenais v. CBC Corp.");
});

test("comparisons and maps lose their inline ids, and nothing else", () => {
  const table = { type: "matrix", rows: ["A"], items: [{ row: "A", column: "B", description: "Service was refused [e3].", evidence_ids: ["e3"] }] };
  assert.deepEqual(cleanSpec(table, {}), { ...table, items: [{ ...table.items[0], description: "Service was refused." }] });
  const map = { type: "network", items: [], network: { nodes: [{ id: "n", label: "Notice", detail: "Two weeks [e1]" }], edges: [{ from: "n", to: "m" }] } };
  assert.deepEqual(cleanSpec(map, {}).network, { nodes: [{ id: "n", label: "Notice", detail: "Two weeks" }], edges: [{ from: "n", to: "m" }] });
});
