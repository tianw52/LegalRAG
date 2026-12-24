const backed = (i) => Array.isArray(i.evidence_ids) && i.evidence_ids.length > 0;

export function ownAnswers(items) {
  const root = items.find((i) => !i.parent);
  const results = items.filter((i) => i.node_type === "outcome");
  return Boolean(root?.edge_label) && results.length > 0 && results.every((i) => !i.edge_label);
}

const EITHER = "Either way";

export const isOutline = (spec) => !["matrix", "network"].includes(spec?.type);

function withSource(items) {
  const byId = new Map(items.map((i) => [i.id, i]));
  const ids = new Set();
  items.filter(backed).forEach((i) => { for (let p = i; p && !ids.has(p.id); p = byId.get(p.parent)) ids.add(p.id); });
  return ids;
}

export function leftOut(items = []) {
  const kept = withSource(items);
  return items.filter((i) => !kept.has(i.id)).length;
}

export function outline(items = []) {
  const byId = new Map(items.map((i) => [i.id, i]));
  const own = ownAnswers(items);
  const repeats = (i, p) => own && p && i.label === p.label;
  const nodes = new Map();
  const needed = withSource(items);
  const shown = (i) => needed.has(i.id) && !repeats(i, byId.get(i.parent));
  items.filter(shown).forEach((i) => nodes.set(i.id, { item: i, answer: null, children: [] }));

  const roots = [];
  for (const node of nodes.values()) {
    let p = byId.get(node.item.parent);
    let answer = p ? (own ? p.edge_label : node.item.edge_label) : null;
    const seen = new Set([node.item.id]);
    while (p && !nodes.has(p.id) && !seen.has(p.id)) {
      seen.add(p.id);
      if (!own) answer = p.edge_label || answer;
      p = byId.get(p.parent);
    }
    if (p && nodes.has(p.id)) {
      node.answer = answer || null;
      nodes.get(p.id).children.push(node);
    } else roots.push(node);
  }
  for (const n of nodes.values()) {
    const count = {};
    n.children.forEach((c) => { count[c.answer] = (count[c.answer] || 0) + 1; });
    n.children.forEach((c) => { if (count[c.answer] > 1) c.answer = null; });
  }
  return roots;
}

export function steps(root) {
  const out = [];
  let node = root;
  while (node) {
    const results = node.children.filter((c) => !c.children.length && c.item.node_type === "outcome");
    const further = node.children.filter((c) => !results.includes(c));
    const factor = further.length === 1 && further[0].answer === EITHER;
    out.push({ node, results, factor, branches: further.length > 1 ? further : [] });
    node = further.length === 1 ? further[0] : null;
  }
  return out;
}

export const stepCount = (list) => list.reduce((n, s) => n + 1 + s.branches.reduce((m, b) => m + stepCount(b.steps), 0), 0);

export function numbered(roots) {
  let n = 0;
  const places = new Map();
  const walk = (root, inside) => steps(root).map((s) => {
    n += 1;
    const at = n;
    const label = cleanLabel(s.node.item.label);
    if (!places.has(label)) places.set(label, { n: at, id: s.node.item.id, label, inside });
    return { ...s, n: at, branches: s.branches.map((b) => ({ node: b, steps: walk(b, [...inside, b.item.id]) })) };
  });
  return { lists: roots.map((r) => walk(r, [])), places };
}

const MEANING = /\s*With (yes|no): ([\s\S]*?)(?=\s*With (?:yes|no): |$)/g;
const GO_TO = /\s*\b(?:Then go|Go) to the question: ([\s\S]+)$/;

export function splitDetail(detail, answers = [], linked = false) {
  const meanings = {};
  const text = (linked ? detail.replace(GO_TO, "") : detail).replace(MEANING, (all, word, meaning) => {
    const answer = word === "yes" ? "Yes" : "No";
    if (!answers.includes(answer)) return all;
    meanings[answer] = meaning.trim();
    return "";
  });
  return { text: text.trim(), meanings };
}

export function goTo(item, places) {
  const inLabel = GO_TO.exec(item.label || "");
  const asked = (inLabel || GO_TO.exec(item.detail || ""))?.[1];
  const place = asked && places?.get(cleanLabel(asked));
  return place ? { ...place, only: Boolean(inLabel) } : null;
}

export function sourcesOf(ids = [], evidenceById = {}) {
  const bySource = new Map();
  for (const id of ids || []) {
    const e = evidenceById[id];
    if (!e) continue;
    const key = e.doc_id || id;
    if (bySource.has(key)) {
      bySource.get(key).ids.push(id);
      continue;
    }
    const name = e.case_name || e.citation || id;
    const cited = e.citation?.startsWith(name) ? e.citation.slice(name.length).replace(/^[,\s]+/, "") : e.citation;
    bySource.set(key, { key, name, about: cited || "", question: e.kind === "question", ids: [id] });
  }
  return [...bySource.values()];
}

export function stepSources(question, results, evidenceById = {}) {
  const list = sourcesOf(question.item.evidence_ids, evidenceById);
  for (const r of results) {
    for (const s of sourcesOf(r.item.evidence_ids, evidenceById)) {
      const known = list.find((x) => x.key === s.key);
      if (!known) list.push({ ...s, only: r.answer && `If ${r.answer.toLowerCase()}` });
      else if (known.only && known.only !== `If ${r.answer?.toLowerCase()}`) known.only = null;
    }
  }
  return list;
}

export function onePath(roots) {
  const forks = (n) => n.children.length > 1 || n.children.some(forks);
  return !roots.some(forks);
}

const PREFIX = /^(grant|rights?|conditions?|restrictions?|exceptions?|outcome|result)\s*:\s*/i;

export const cleanLabel = (s) => String(s || "").replace(PREFIX, "").trim();

const IDS = /\s*\[e\d+(?:,\s*e\d+)*\](?:\s*(?:,|and|,\s*and)\s*\[e\d+(?:,\s*e\d+)*\])*/g;
const NEEDS_NAME = /\b(in|by|from|under|see|per)$/i;

export function cleanSpec(spec, evidenceById) {
  const clean = (items) => items?.map((i) => ({ ...i,
    ...(i.description && { description: cleanDetail(i.description, evidenceById) }), ...(i.detail && { detail: cleanDetail(i.detail, evidenceById) }) }));
  const { items, network } = spec;
  return { ...spec, items: clean(items), ...(network && { network: { ...network, nodes: clean(network.nodes), edges: clean(network.edges) } }) };
}

export function cleanDetail(text, evidenceById = {}) {
  const s = String(text || "").replace(/\*([^*]+)\*/g, "$1");
  return s.replace(IDS, (ids, at) => {
    if (!NEEDS_NAME.test(s.slice(0, at)) && at > 0) return "";
    const names = [...new Set(ids.match(/e\d+/g).map((id) => evidenceById[id]?.case_name || evidenceById[id]?.citation).filter(Boolean))];
    const list = names.length ? names.slice(0, 2).join(" and ") : "the cited source";
    return `${at > 0 ? " " : ""}${list}`;
  }).replace(/\.\.(?!\.)/g, ".").trim();
}
