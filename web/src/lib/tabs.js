// The exploration's tabs (header order).
export const TABS = [
  { id: "overview", label: "Overview" },
  { id: "whatif", label: "Fact Breakdown" },
  { id: "whatiftable", label: "What-if Table" },
  { id: "sources", label: "Sources" },
  { id: "profile", label: "Case profile" },
  { id: "outcomes", label: "Outcomes" },
  { id: "timeline", label: "Timeline" },
  { id: "relations", label: "Relations" },
  { id: "place", label: "Case map" },
  { id: "map", label: "Similar cases" },
  { id: "chat", label: "From chat" },
];
export const TAB_LABEL = Object.fromEntries(TABS.map((t) => [t.id, t.label]));
