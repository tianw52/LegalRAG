// The exploration's tabs (header order).  `count` = key of lib/stats.js runCounts().
export const TABS = [
  { id: "overview", label: "Overview" },
  { id: "whatif", label: "Fact Breakdown", count: "facts" },
  { id: "whatiftable", label: "What-if Table", count: "facts" },
  { id: "sources", label: "Sources", count: "documents" },
  { id: "profile", label: "Case profile" },
  { id: "outcomes", label: "Outcomes" },
  { id: "timeline", label: "Timeline" },
  { id: "relations", label: "Relations", count: "maps" },
  { id: "chat", label: "From chat", count: "chatViews" },
];
export const TAB_LABEL = Object.fromEntries(TABS.map((t) => [t.id, t.label]));
