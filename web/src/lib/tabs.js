// The exploration's tabs (header order); `tip` shows on hover and focus.
export const TABS = [
  { id: "overview", label: "Overview", tip: "See the short answer and what could change it." },
  { id: "map", label: "Similar cases", tip: "Find cases close to yours, even ones your search left out." },
  { id: "sources", label: "Sources", tip: "Read the passages behind the answer." },
  { id: "hub", label: "Case Hub", tip: "Compare your sources by year, jurisdiction, court and outcome." },
  { id: "board", label: "My board", tip: "Collect charts, quotes and cases to share or print." },
];
export const FACTS = "facts"; // facts and legal test: a page opened from the Overview, not a tab
export const TAB_LABEL = { ...Object.fromEntries(TABS.map((t) => [t.id, t.label])), [FACTS]: "Facts and legal test" };

// A saved chat thread may name a tab that was merged into another one.
const MERGED = { whatif: FACTS, whatiftable: FACTS, relations: FACTS, profile: "hub", outcomes: "hub", timeline: "hub", place: "hub", chat: "board" };
export const tabId = (id) => (TAB_LABEL[id] ? id : MERGED[id] || "overview");
