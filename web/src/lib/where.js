// What an exploration searches: chosen on the Home page, kept on the run (run.where) and
// sent with the question and its chat (legalrag/explore/profile.py Where).
//   province   a jurisdiction code, or "all"
//   federal, cases, laws   included or not
import { placeName } from "./jurisdiction.js";

export const whereFor = (province) => ({ province: province || "all", federal: true, cases: true, laws: true });

export function inWhere(doc, where) {
  if (!(doc.doc_type === "statute" ? where.laws : where.cases)) return false;
  if (doc.jurisdiction === "federal") return where.federal;
  if (!doc.jurisdiction || doc.jurisdiction === "unknown") return true; // the server never leaves these out
  return where.province === "all" || doc.jurisdiction === where.province;
}

export const searchable = (where) => where.cases || where.laws;

export function whereRequest(where) {
  const both = where.cases && where.laws;
  return { province: where.province, federal: where.federal, doc_types: both ? null : [where.cases ? "case" : "statute"] };
}

// "British Columbia and federal, laws only"
export function whereText(where) {
  const all = where.province === "all";
  const place = all ? (where.federal ? "All of Canada" : "All provinces, no federal")
    : `${placeName(where.province)}${where.federal ? " and federal" : ""}`;
  return `${place}${where.cases && where.laws ? "" : where.cases ? ", cases only" : ", laws only"}`;
}

// The user's searches, newest first, each once: the last run of a question in a place.
// [{run, place}]; `place` tells the same question apart when it was asked of more than one.
export function latestSearches(runs) {
  const last = new Map(runs.map((run) => [`${run.question}|${whereText(whereOf(run))}`, run]));
  const kept = runs.filter((run) => [...last.values()].includes(run)).reverse();
  return kept.map((run) => ({
    run, place: kept.some((o) => o !== run && o.question === run.question) ? whereText(whereOf(run)) : null,
  }));
}

// The search of any run; runs saved before `where` existed have a scope and a province.
export const whereOf = (run) => run.where || whereFor(run.scope === "all" ? null : run.province);
