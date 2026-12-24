import { placeInText } from "./jurisdiction.js";

export const WEIGHTS = [
  { key: "law", label: "Written law" },
  { key: "must", label: "Must be followed" },
  { key: "federal", label: "Must be followed in federal cases" },
  { key: "usual", label: "Usually followed" },
  { key: "helps", label: "Can help" },
  { key: "elsewhere", label: "Law of another province" },
];
export const WEIGHT_LABEL = Object.fromEntries(WEIGHTS.map((w) => [w.key, w.label]));

const BELOW_APPEAL = new Set(["ONSCDC"]);

export function authorityOf(doc, province) {
  const { key, note } = weigh(doc, province);
  return { key, label: WEIGHT_LABEL[key], note };
}

const levelOf = (doc) => doc.court_level || doc.card?.court_level || "unknown";

function weigh(doc, province) {
  const from = doc.jurisdiction;
  const federal = from === "federal";
  const home = province && province !== "all" ? province : from;
  const own = from === home;
  const here = placeInText(home) || "your province";
  const there = placeInText(from);

  const apex = levelOf(doc) === "apex" || doc.court_abbrev === "SCC";
  if (!apex && (!from || from === "unknown")) return { key: "helps", note: "We could not tell where this comes from. Check it before you rely on it." };

  if (doc.doc_type === "statute") {
    if (federal) return { key: "law", note: "A federal law. It applies everywhere in Canada." };
    if (own) return { key: "law", note: `A law of ${here}.` };
    return { key: "elsewhere", note: `${there ? `A law of ${there}` : "A law of another province"}. It does not apply in ${here}.` };
  }

  const level = levelOf(doc);
  if (apex) return { key: "must", note: "Every court in Canada must follow the Supreme Court." };
  if (level === "unknown") return { key: "helps", note: "The court is not identified, so check it before you rely on this case." };
  if (!federal && !own) {
    return { key: "helps", note: `Courts in ${here} do not have to follow a decision from ${there || "another province"}, but it can persuade them.` };
  }
  if (level === "appeal" && !BELOW_APPEAL.has(doc.court_abbrev)) {
    if (federal) {
      return {
        key: "federal",
        note: "Federal courts and tribunals must follow it, for example in tax, immigration and employment insurance cases. Provincial courts do not have to.",
      };
    }
    return { key: "must", note: `Lower courts and tribunals in ${here} must follow it.` };
  }
  if (level === "appeal" || level === "superior") {
    if (doc.court_abbrev === "TCC") return { key: "usual", note: "Other Tax Court judges usually follow it, but do not have to. Decisions made under its informal procedure are not precedents." };
    return {
      key: "usual",
      note: `${federal ? "Federal tribunals" : `Lower courts and tribunals in ${here}`} must follow it. Judges of the same court usually do.${federal ? " Provincial courts do not have to." : ""}`,
    };
  }
  return { key: "helps", note: "Other judges do not have to follow it, but it shows how similar cases are decided." };
}
