import { placeInText } from "./jurisdiction.js";

export const FEW = 50;

const count = (n, word) => `${n === 0 ? "no" : `only ${n}`} ${word}${n === 1 ? "" : "s"}`;

export function coverageNote(province, documents) {
  const place = province !== "federal" && placeInText(province);
  if (!place || !documents) return null;
  const n = documents[province] || 0;
  const notes = [];
  if (n < FEW) {
    notes.push(`This collection has ${count(n, "document")} from ${place}. Federal law and Supreme Court decisions apply there too, `
      + "but local rules, such as those on housing and jobs, can differ. Check them before you act.");
  }
  if (province === "QC") {
    notes.push("Quebec uses its Civil Code for private matters such as contracts, property and family, "
      + "so cases from other provinces are a weaker guide there.");
  }
  return notes.length ? notes.join(" ") : null;
}
