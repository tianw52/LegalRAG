import assert from "node:assert/strict";
import test from "node:test";
import { splitTerms } from "./glossary.js";

const words = (text, seen) => splitTerms(text, seen).filter((p) => typeof p !== "string").map((p) => p.word);
const joined = (text) => splitTerms(text).map((p) => (typeof p === "string" ? p : p.word)).join("");

test("the text itself never changes", () => {
  for (const t of ["", "No terms here.", "The plaintiff's claim is time-barred.", "Damages, damages and Damages."]) assert.equal(joined(t), t);
  assert.deepEqual(splitTerms(undefined), []);
});

test("the longest term wins and each term shows once", () => {
  assert.deepEqual(words("Contributory negligence is not negligence."), ["Contributory negligence", "negligence"]);
  assert.deepEqual(words("The plaintiff and other plaintiffs asked for damages; damages were refused."), ["plaintiff", "damages"]);
  const seen = new Set();
  words("A tribunal decided.", seen);
  assert.deepEqual(words("The tribunal agreed.", seen), []);
});

test("parts of words and everyday uses are left alone", () => {
  assert.deepEqual(words("She took it into consideration and got access."), []);
  assert.deepEqual(words("A charter flight, a promotion and non-negligent acts."), []);
  assert.deepEqual(words("The Charter applies to the Crown."), ["Charter", "the Crown"]);
});

test("a word with another sense gets no wrong note", () => {
  for (const t of [
    "They were common law partners.", "A common-law relationship.", "You must remit CPP contributions to the CRA.",
    "Deductions remitted to the CRA on time.", "The Vancouver Charter applies.", "The Charter of the French Language.",
    "Her range of motion was limited.", "The council passed a motion.", "The tenant damages the unit.", "Three job applicants.",
    "He had money set aside for rent.", "You should set aside $500 each month.", "The landlord gave reasonable notice before entering.",
    "Remorse can mitigate the sentence.", "Paying this amount of child support would cause undue hardship.",
  ]) assert.deepEqual(words(t), [], t);
});

test("the legal sense still gets its note", () => {
  const term = (t) => splitTerms(t).filter((p) => typeof p !== "string").map((p) => p.term);
  assert.deepEqual(term("At common law, notice was required."), ["common law"]);
  assert.deepEqual(term("The matter was remitted to the Board."), ["remitted"]);
  assert.deepEqual(term("The court remitted the case back to a new umpire."), ["remitted"]);
  assert.deepEqual(term("Issue estoppel applies."), ["issue estoppel"]);
  assert.deepEqual(term("The Quebec Charter applies."), ["Quebec Charter"]);
  assert.deepEqual(term("The judge ordered damages."), ["damages"]);
  assert.deepEqual(term("The decision was set aside."), ["set aside"]);
  assert.deepEqual(term("The employer owed reasonable notice."), ["reasonable notice"]);
  assert.deepEqual(term("He was held on remand."), ["remand"]);
});
