# LegalRAG Explore — web UI

React 18 + Vite 5 (plain JavaScript). Talks to the FastAPI backend in
`legalrag/api/app.py`; in dev, Vite proxies `/api` to `http://127.0.0.1:8000`.

```bash
npm ci           # exact versions from package-lock.json (Node ≥ 18)
npm run dev      # http://localhost:5173 (API must be running on :8000)
npm run build    # static bundle in dist/ (host anywhere; set VITE_API_BASE if the API is on another origin)
npm run smoke    # headless Chrome end-to-end test → ../logs/ui-smoke/*.png (FULL=1 for LLM views, ASK=0 skips chat)
```

## Structure

Design: "LegalRAG Explorer Redesign" canvas (paper ground, ink type, one hot accent,
condensed display caps, mono labels). Tokens and all styles: `src/theme.css`.

```
src/
  main.jsx               entry; global styles (theme.css + vendor renderer CSS)
  App.jsx                session routing: Login → Onboarding → Home ↔ Exploration
  api.js                 REST calls + exploreStream() / chatStream() (NDJSON readers)
  theme.css              design tokens (:root) + every style
  pages/
    Login.jsx            dev-only name login
    Onboarding.jsx       one question per step: province tile map, familiarity, goal, topics
    Home.jsx             ask, benchmark questions (precomputed demos), this session's explorations
    Exploration.jsx      header tabs (locked until ready), progress line, Ask panel beside the tabs
  tabs/                  one per exploration tab; all read the same run state
    OverviewTab.jsx      you asked · progress · topic + summary + top sources · narrow it down · tab cards · follow-ups
    WhatIfTab.jsx        fact toggles ("If not →"), shared with the Overview's answers
    SourcesTab.jsx       case hub: facets (shared run.filter), relevance strip + case table (sortable header; length bar, where the matches are), CaseReader
    ProfileTab.jsx       case profile: length, court ladder, statutes in common, most cited, who against whom (filters and colours shared)
    OutcomesTab.jsx      how the courts decided: bars per outcome group / court level / jurisdiction / decade, segments = who succeeded; click a segment → its cases, filter Sources, ask
    TimelineTab.jsx      relevance over time: year × relevance scatter with band lines; drag across years to filter
    RelationsTab.jsx     planner-chosen maps (0–3) via the Demo renderers
  components/            reusable UI
    AppHeader.jsx        top bar; ProfileControls (province pill + account menu)
    ProgressPanel.jsx    build progress per stage + "ready now" links (Overview while building)
    ChatPanel.jsx        Ask panel: threads, "looking at" context + pin, cited answers
    ProvinceTiles.jsx    tile map of Canada (onboarding picker)
    primitives.jsx       Dot, JurisdictionLegend, SplitBar, Switch, Segmented, SourceLinks, Pending, TabHead, Skeleton
    HighlightedText.jsx  document text with passages marked by char offsets (shaded by band) + decision quote; minimap marks
    DemoViz.jsx          wrapper around the Demo renderers (window.VizRenderers)
    TracePanel.jsx       "Under the hood" drawer (GET /api/traces/{id})
    CaseReader.jsx       Sources' right column: outcome, case card, cites / cited by among the results, full text shaded by band, jump to the decision
    Meta.jsx             metadata row (court, year, citation, …) spaced by CSS gap; no dot dividers
    OutcomeChip.jsx      a case's outcome: the court's words, coloured by who succeeded
    FilterBar.jsx        active case filters as removable chips + "Colour by" switch
    FacetList.jsx        one facet as clickable count bars (select / clear)
    ColorLegend.jsx      legend of the shared "Colour by", only the colours present
    charts/StackedBar.jsx     bar split into segments by count, n shown, clickable segments
    charts/RelevanceStrip.jsx one tick per case (height = relevance), band lines, weak faded
    charts/MatchPositions.jsx where a case's passages sit in its text, ticks shaded by band (Sources table)
    charts/LengthStrip.jsx    dot per case on a log scale of words, median tick
    charts/CourtLadder.jsx    court levels in hierarchy order, a square per decision
    charts/StatuteBars.jsx    statutes named by ≥ 2 cases, ranked bars, click to filter
    charts/MostCited.jsx      cases cited by the others, ranked, rows open to the citing cases; CaseLink
    charts/PartyGrid.jsx      first- v. second-named party type, 4 × 4 counts, click to filter
    charts/YearRelevance.jsx  year × relevance scatter with a drag-to-filter year brush
    charts/useWidth.js        element width via ResizeObserver, for SVG charts drawn at real size
  lib/                   framework-free logic
    useExplorations.js   hook: runs, active run, explore() streaming, openDemo(), updateRun()
    exploration.js       run state + applyEvent() reducer (with arrival times) + demoRun() replay
    progress.js          stages, % and tab readiness derived from a run's milestones
    facts.js             fact statuses + answers ↔ What-if toggles
    tabs.js              tab ids and labels
    stats.js             derived numbers (documents, group counts, year span, counts for the Home page)
    cases.js             cases of a run + facets, filters (incl. statute, parties, years), counts, colours, legends, outcome labels (cases.test.js)
    profile.js           data for the Case profile charts, citation links, passage positions (profile.test.js)
    jurisdiction.js      groups + colours + labels, province tile layout
    selection.js         selection model for diagram items
    storage.js           localStorage wrappers that never throw
  vendor/                copied from ../Demo (Reyhaneh) — keep in sync, don't edit here
scripts/
  smoke.mjs              headless-Chrome end-to-end test (quick by default; FULL=1 waits for LLM views)
```

Unit tests for the framework-free logic: `npm test` (Node's built-in runner, `src/lib/*.test.js`).

## Conventions

- **Evidence links are the shared interaction.** Anything that cites passages renders
  `<SourceLinks ids={…} onOpen={openEvidence} />`, which jumps to the Sources tab reader at
  that passage.
- **Adding a pre-defined view:**
  1. Return a `View` from `legalrag/explore/views.py`.
  2. Read it from `run.views[<view_id>]` in a tab under `src/tabs/` (or add a tab in
     `pages/Exploration.jsx`).
- **Adding an ad-hoc view kind:** no frontend change if it uses an existing Demo renderer.
  Add it to `catalog:` in `legalrag/prompts/explore_views.yaml` and to `ADHOC_OUTPUTS` in
  `legalrag/explore/schemas.py`.
- **Per-run UI state lives on the run** (`run.answers`, `run.chat`, `run.filter`,
  `run.colorBy`), changed through `updateRun(fn)`, so it survives tab switches and
  reopening an exploration. Runs saved before a field existed lack it: read it as
  `run.filter || {}`.
- **The Ask panel follows what you look at.** Tabs report their selection with
  `onLook(item, detail?)` (e.g. a case name and its passage id or year);
  `Exploration.jsx` turns it into the "Looking at" context ("Sources: R v Smith (e2)")
  sent with each question.
- **No dot dividers.** Never separate items with a middle dot or any other dot glyph. Use
  `<Meta items={[…]} />` (spacing), a label, or a comma in prose.
- **Case data comes through `lib/cases.js`.** `runCases(run)` fills defaults, so old demos
  and a missing cards index never break a tab. Outcome parts are hidden when no case has
  an outcome.
- **Profile options and prompts are not in the frontend.** They come from
  `legalrag/prompts/explore_policy.yaml` through the API.
