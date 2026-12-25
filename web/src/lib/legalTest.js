// The legal test (a decision_tree view) as a tree that follows the user's answers.
//
// A question may name the fact it asks about (`fact_id`) and the answer that fact being true
// gives (`fact_answer`); its answer is then the fact's (run.answers).  Other questions keep
// their own answer in run.testAnswers[question id].
import { factState } from "./facts.js";
import { goTo, numbered, outline } from "./outline.js";

const EITHER = "Either way";
const isYesNo = (a) => a === "Yes" || a === "No";
const other = (a) => (a === "Yes" ? "No" : "Yes");

export const testTree = (spec) => outline(spec?.items || []);
export const answersOf = (node) => [...new Set(node.children.map((c) => c.answer).filter((a) => a && a !== EITHER))];

// The fact that settles a question, when both were linked and the question is a yes or no one.
export function factOf(node, facts) {
  return node.item.fact_id && answersOf(node).every(isYesNo) ? facts.find((f) => f.id === node.item.fact_id) || null : null;
}

// The answer to a question, or null when it is open.
export function answerOf(node, { facts, answers = {}, testAnswers = {} }) {
  const fact = factOf(node, facts);
  if (!fact) return testAnswers[node.item.id] || null;
  const { value } = factState(fact, answers);
  if (value === "unsure") return null;
  const yes = node.item.fact_answer === "no" ? "No" : "Yes";
  return value === "yes" ? yes : other(yes);
}

// What to store when the user answers a question: {answers} or {testAnswers} to merge into the run.
export function answerPatch(node, answer, facts) {
  const fact = factOf(node, facts);
  if (!fact) return { testAnswers: { [node.item.id]: answer } };
  const yes = node.item.fact_answer === "no" ? "No" : "Yes";
  return { answers: { [fact.id]: !answer ? "unsure" : answer === yes ? "yes" : "no" } };
}

// Follow the answers from the first question: {reached: Set of ids, end: the node they stop at}.
export function testPath(roots, state) {
  const { places } = numbered(roots);
  const byId = new Map();
  const index = (n) => {
    byId.set(n.item.id, n);
    n.children.forEach(index);
  };
  roots.forEach(index);
  const reached = new Set();
  let node = roots[0] || null;
  let end = node;
  while (node && !reached.has(node.item.id)) {
    reached.add(node.item.id);
    end = node;
    const jump = goTo(node.item, places);
    const answer = answerOf(node, state);
    node = jump && !node.children.length ? byId.get(jump.id)
      : node.children.find((c) => c.answer === EITHER) || (answer && node.children.find((c) => c.answer === answer)) || null;
  }
  return { reached, end };
}
