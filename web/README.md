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
  main.jsx               entry; global styles (theme.css)
  App.jsx                session routing: Login → Onboarding → Home ↔ Exploration
  api.js                 REST calls + exploreStream() / chatStream() (NDJSON readers)
  theme.css              design tokens (:root) + every style
  pages/
    Login.jsx            dev-only name login
    Onboarding.jsx       one question per step: province tile map, familiarity, goal, topics
    Home.jsx             ask, example questions (precomputed demos), this session's explorations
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
    ChatPanel.jsx        Ask panel: threads, "looking at" context + pin, cited answers, Stop, Copy; stays mounted while closed
    ProvinceTiles.jsx    tile map of Canada (onboarding picker)
    primitives.jsx       Dot, JurisdictionLegend, SplitBar, Switch, Segmented, SourceLinks, Pending, TabHead, Skeleton
    HighlightedText.jsx  document text with passages marked by char offsets (shaded by band) + decision quote; minimap marks
    DemoViz.jsx          agent-built views: comparisons and concept maps by the Demo renderers (window.VizRenderers), the rest by OutlineView
    OutlineView.jsx      legal tests, rules and sequences as numbered steps with their sources beside them; branches fold
    SourceRows.jsx       sources by name and citation (steps, side panel of the drawings)
    Terms.jsx            text with its legal words underlined; a click or hover shows the plain meaning
    TabBoundary.jsx      catches an error inside one tab, so the rest of the app keeps working
    TracePanel.jsx       "Under the hood" drawer (GET /api/traces/{id})
    CaseReader.jsx       Sources' right column: outcome, case card, cites / cited by among the results, full text shaded by band, jump to the decision
    Meta.jsx             metadata row (court, year, citation, …) spaced by CSS gap; no dot dividers
    OutcomeChip.jsx      a case's outcome: the court's words, coloured by who succeeded
    FilterBar.jsx        relevance, jurisdiction and court level dropdowns, chips for other active filters, "Colour by" switch
    FilterPick.jsx       one filter dropdown; choices without cases stay in the list, greyed out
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
    charts/ChartTip.jsx       the box beside the pointer: name, court, year and one value (Timeline, Length, Relevance, map)
    charts/ChartDot.jsx       one dot that works with the keyboard and a screen reader
    charts/useDots.js         which dot is nearest to the pointer, for pointing and for clicking
    charts/useWidth.js        element width via ResizeObserver, for SVG charts drawn at real size
  lib/                   framework-free logic
    useExplorations.js   hook: runs, active run, explore() streaming, openDemo(), updateRun(), saving
    savedRuns.js         explorations kept in sessionStorage until the tab is closed or the user logs out (savedRuns.test.js)
    useNav.js            hook: page, exploration and tab as steps in the browser history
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
    listKeys.js          which choice a key goes to in a filter dropdown (listKeys.test.js)
    outline.js           trees and sequences as nested steps: answers per branch, sources, clean text (outline.test.js)
    canadaMap.js         outlines of the provinces, written by scripts/canada_map.mjs
    places.js            Case map: place of a source, counts, what a place means (places.test.js)
    authority.js         how binding a source is for the user's province; same rules as explore/authority.py,
                         both tested on tests/fixtures/authority_cases.json (authority.test.js)
    coverage.js          note when the collection holds little law from the user's province (coverage.test.js)
    chatText.js          a chat answer as paragraphs, lists, headings and tables; source names; text for Copy (chatText.test.js)
    chatScroll.js        where the chat scrolls to, and when the reader has taken over (chatScroll.test.js)
    useKept.js           hook: state of a map (chosen step, folded branches, chosen map) that survives leaving the tab
    useFitBelow.js       hook: how much of the page is above a sticky panel, so the panel fits the screen
    glossary.js          plain meanings of legal words, and finding them in a text (glossary.test.js)
    lawyer.js            "Before you see a lawyer": questions, facts, sources, legal aid links (lawyer.test.js)
    oldLaws.js           Acts since replaced, for the "Older law" label (oldLaws.test.js)
    links.js             name of the site a document link opens (links.test.js)
    nearby.js            Similar cases map: what is shown, labels, which dot the pointer means, documents close to the question (nearby.test.js)
  vendor/                copied from ../Demo (Reyhaneh) — keep in sync, don't edit here
scripts/
  canada_map.mjs         builds src/lib/canadaMap.js from Natural Earth borders (public domain)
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
- **Weight in court comes through `lib/authority.js`.** Never write "binding" or "must be followed"
  by hand. A rule change goes into `authority.js`, `legalrag/explore/authority.py` and the shared
  table `tests/fixtures/authority_cases.json`; the tests on both sides read that table.
- **Case data comes through `lib/cases.js`.** `runCases(run)` fills defaults, so old demos
  and a missing cards index never break a tab. Outcome parts are hidden when no case has
  an outcome.
- **Profile options and prompts are not in the frontend.** They come from
  `legalrag/prompts/explore_policy.yaml` through the API.
