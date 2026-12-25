import { runFacts } from "./facts.js";
import { runDocuments } from "./stats.js";

const MAX_FACTS = 5;
const MAX_SOURCES = 3;

export function lawyerPrep(run) {
  return {
    questions: run?.plan?.lawyer_questions || [],
    facts: runFacts(run)
      .filter((f) => f.status !== "stated" && !["yes", "no"].includes(run.answers?.[f.id]))
      .slice(0, MAX_FACTS),
    sources: runDocuments(run).slice(0, MAX_SOURCES),
  };
}

export function lawyerText(run) {
  const { questions, facts, sources } = lawyerPrep(run);
  const part = (title, lines) => (lines.length ? [title, ...lines.map((l) => `- ${l}`), ""] : []);
  return [
    `My question: ${run.question}`, "",
    ...part("Questions to ask:", questions),
    ...part("Be ready to say if each of these is true:", facts.map((f) => f.text)),
    ...part("Cases and laws I found (not legal advice, please check them):",
      sources.map((d) => [d.case_name, d.citation, d.url].filter(Boolean).join(", "))),
  ].join("\n").trim();
}
