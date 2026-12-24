const ENTRIES = [
  [["limitation period", "limitation periods", "statute of limitations"], "The time you have to start a legal case. After it ends, it is usually too late."],
  [["time-barred", "statute-barred"], "Too late to bring to court, because the time limit has passed."],
  [["discoverability", "discovery rule"], "The rule that a time limit starts when you knew, or should have known, that you had a claim."],
  [["tolling", "tolled"], "Pausing a time limit, so the days do not count."],
  [["plaintiff", "plaintiffs"], "The person who starts a lawsuit."],
  [["defendant", "defendants"], "The person a lawsuit is against, or the person accused in a criminal case."],
  [["applicant", "applicants"], "The person who asks a court or tribunal for a decision.", { notAfter: /\b(job|qualified|successful)\s+$/i }],
  [["respondent", "respondents"], "The person who answers an application or an appeal."],
  [["appellant", "appellants"], "The person who asks a higher court to change a decision."],
  [["claimant", "claimants"], "The person who asks for a benefit, money or refugee protection."],
  [["complainant", "complainants"], "The person who says they were wronged, for example in a human rights or criminal case."],
  [["the accused"], "The person charged with a crime."],
  [["the Crown"], "The government. In criminal cases, the prosecutor."],
  [["tribunal", "tribunals"], "A body that decides one kind of dispute, such as rent or human rights. It is less formal than a court."],
  [["adjudicator", "adjudicators"], "The person who decides a case at a tribunal."],
  [["arbitrator", "arbitrators"], "A decision maker outside the courts, often in union or tenancy cases."],
  [["jurisdiction"], "The power of a court to decide a case, or the place whose law applies."],
  [["judicial review"], "Asking a court to check that a tribunal or government decision was made fairly and lawfully."],
  [["standard of review"], "How closely a higher court checks the decision it is reviewing."],
  [["procedural fairness", "natural justice"], "Your right to know the case against you and to be heard by someone neutral."],
  [["set aside"], "To cancel a decision or an agreement.", { notAfter: /\b(money|funds?|time|land|savings|amounts?|reserves?)\s+(\w+\s+){0,2}$/i,
    notBefore: /^\s+(\$|\d|some|enough|extra|money|funds?|time)/i }],
  [["quash", "quashed"], "To cancel a decision."],
  [["remitted"], "Sent back to be decided again.",
    { onlyBefore: /^\s+(it\s+|(the|this)\s+(matter|case|claim|issue|appeal|complaint|file)\s+)?(back\s+)?(to|for)\b(?!\s+(the\s+)?(CRA|Canada Revenue|Receiver|government|Minister))/i }],
  [["remand"], "Held in custody until the next court date.", { notBefore: /^\s+(the|this|it|to)\b/i }],
  [["leave to appeal"], "Permission to appeal. Some appeals need it first."],
  [["motion", "motions"], "A request for a judge to decide one point before the case ends.",
    { notAfter: /\b(range of|passed a|in|slow)\s+$/i }],
  [["summary judgment"], "A decision without a full trial, when a trial is not needed to decide."],
  [["statement of claim"], "The paper that starts a lawsuit and says what you want and why."],
  [["class action", "class actions"], "One lawsuit for many people with the same kind of claim."],
  [["affidavit", "affidavits"], "A written statement you swear is true."],
  [["hearsay"], "Repeating what someone else said to prove that it is true. Courts often do not accept it."],
  [["burden of proof", "onus"], "Who has to prove a point."],
  [["balance of probabilities"], "More likely than not. This is the level of proof in most cases that are not criminal."],
  [["beyond a reasonable doubt"], "The high level of proof needed to convict someone of a crime."],
  [["prima facie"], "Enough evidence at first sight, unless the other side answers it."],
  [["rebuttable presumption", "presumption"], "Something the court accepts as true until someone proves otherwise."],
  [["prohibited ground", "prohibited grounds", "protected ground", "protected grounds"], "A personal trait, such as race, sex, age or disability, that the law says may not be used against you."],
  [["duty to accommodate"], "The duty to adjust rules or work so that a person protected by human rights law can take part."],
  [["undue hardship"], "The point where adjusting would cost too much or be unsafe, so the duty to accommodate ends.",
    { notIn: /\bsupport\b/i }],
  [["just cause"], "A good enough legal reason, for example to end a job."],
  [["constructive dismissal", "constructively dismissed"], "When an employer changes a job so much that it counts as being fired."],
  [["wrongful dismissal", "wrongfully dismissed"], "Being fired without the notice or pay the law or contract requires."],
  [["reasonable notice"], "The warning time, or pay in its place, owed when a job ends without cause.",
    { onlyIn: /\b(job|employ|dismiss|terminat|fired|worker|severance)/i }],
  [["collective agreement", "collective agreements"], "The contract between a union and an employer."],
  [["grievance", "grievances"], "A formal complaint under a union contract."],
  [["negligence", "negligent"], "Not taking reasonable care, so that someone is harmed."],
  [["contributory negligence"], "Being partly at fault for your own injury, which can lower what you are paid."],
  [["duty of care"], "The legal duty to take reasonable care not to harm someone."],
  [["vicarious liability", "vicariously liable"], "Being responsible for what someone else did, such as an employer for an employee."],
  [["liability", "liable"], "Legal responsibility for something."],
  [["damages"], "Money a court orders one side to pay the other.", { notBefore: /^\s+(the|a|an|your|their|his|her|its|property)\b/i }],
  [["punitive damages"], "Extra money ordered to punish very bad conduct."],
  [["mitigate", "duty to mitigate", "mitigation"], "Taking reasonable steps to keep your losses small.", { notIn: /sentenc|blameworth/i }],
  [["indemnify", "indemnity"], "To cover someone else's loss or cost."],
  [["injunction", "injunctions"], "A court order to do something or to stop doing it."],
  [["fiduciary duty", "fiduciary"], "The duty to put another person's interests first, for example as a trustee."],
  [["unconscionable", "unconscionability"], "So unfair, between unequal sides, that a court will not enforce it."],
  [["issue estoppel", "res judicata"], "A rule that a point already decided between the same sides cannot be argued again."],
  [["estoppel"], "A rule that can hold you to what you said when someone relied on it."],
  [["aggravating factors", "aggravating factor"], "Facts that make a sentence heavier."],
  [["mitigating factors", "mitigating factor"], "Facts that make a sentence lighter."],
  [["indictable offence", "indictable offences", "indictable"], "A more serious crime, with a longer possible sentence."],
  [["summary conviction"], "A less serious crime, with a simpler process and lower maximum sentence."],
  [["Charter"], "The Canadian Charter of Rights and Freedoms. It protects basic rights against government action.",
    { notAfter: /\b(Vancouver|Community|Qu[eé]bec|Qu[eé]bec's)\s+$/i, notBefore: /^\s+of\s+(human rights|the French)/i }],
  [["Quebec Charter", "Québec Charter"], "Quebec's Charter of human rights and freedoms. It also applies to businesses and people, not only to the government."],
  [["common law"], "Law made by judges' decisions over time, not by a statute.",
    { notBefore: /^[\s-]+(partner|spouse|relationship|marriage|couple|union|husband|wife)/i }],
  [["statute", "statutes"], "A law passed by Parliament or a provincial legislature."],
];

const CASED = new Set(["Charter", "the Crown", "Quebec Charter", "Québec Charter"]);

const BY_FORM = new Map(ENTRIES.flatMap(([forms, meaning, rules]) =>
  forms.map((f) => [f.toLowerCase(), { term: forms[0], meaning, rules, cased: CASED.has(f) ? f : null }])));

const PATTERN = new RegExp(
  `(?<![\\w-])(${[...BY_FORM.keys()].sort((a, b) => b.length - a.length).map((f) => f.replace(/[-]/g, "\\-")).join("|")})(?![\\w-])`, "gi");

function fits(rules, text, start, end) {
  if (!rules) return true;
  const before = text.slice(0, start);
  const after = text.slice(end);
  return !(rules.notAfter?.test(before) || rules.notBefore?.test(after) || rules.notIn?.test(text)
    || (rules.onlyBefore && !rules.onlyBefore.test(after)) || (rules.onlyIn && !rules.onlyIn.test(text)));
}

export function splitTerms(text, seen = new Set()) {
  const out = [];
  let last = 0;
  for (const m of String(text ?? "").matchAll(PATTERN)) {
    const entry = BY_FORM.get(m[0].toLowerCase());
    if (seen.has(entry.term) || (entry.cased && m[0] !== entry.cased)
      || !fits(entry.rules, text, m.index, m.index + m[0].length)) continue;
    seen.add(entry.term);
    if (m.index > last) out.push(text.slice(last, m.index));
    out.push({ word: m[0], term: entry.term, meaning: entry.meaning });
    last = m.index + m[0].length;
  }
  if (last < (text?.length || 0)) out.push(text.slice(last));
  return out;
}
