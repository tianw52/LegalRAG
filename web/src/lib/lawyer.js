import { runFacts } from "./facts.js";
import { runDocuments } from "./stats.js";

const LEGAL_AID = {
  BC: ["Legal Aid BC", "https://legalaid.bc.ca/"],
  AB: ["Legal Aid Alberta", "https://www.legalaid.ab.ca/"],
  SK: ["Legal Aid Saskatchewan", "https://legalaid.sk.ca/"],
  MB: ["Legal Aid Manitoba", "https://www.legalaid.mb.ca/"],
  ON: ["Legal Aid Ontario", "https://www.legalaid.on.ca/"],
  QC: ["Commission des services juridiques", "https://www.csj.qc.ca/"],
  NB: ["New Brunswick Legal Aid", "https://www.legalaid-aidejuridique-nb.ca/"],
  NS: ["Nova Scotia Legal Aid", "https://www.nslegalaid.ca/"],
  PE: ["Prince Edward Island Legal Aid", "https://www.princeedwardisland.ca/en/information/justice-and-public-safety/legal-aid"],
  NL: ["Legal Aid NL", "https://www.legalaid.nl.ca/"],
  YT: ["Yukon Legal Aid", "https://www.yukonlegalaid.ca/"],
  NT: ["Legal Aid Northwest Territories", "https://www.justice.gov.nt.ca/en/legal-aid/"],
};

export function legalAid(province) {
  const found = LEGAL_AID[province];
  return found ? { name: found[0], url: found[1] } : null;
}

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
