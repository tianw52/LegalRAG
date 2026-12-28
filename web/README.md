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

Design: row I of the "LegalRAG Explorer" canvas (paper ground, ink type, condensed display caps).
Tokens and all styles: `src/theme.css`. Nothing is under 16px. `--rule` starts a section, `--edge` surrounds a card, hairlines only separate list rows.

One set of marks everywhere, labelled with `<Legend>`: colour = jurisdiction (orange your province,
blue federal, purple other, grey not searched or not in the sources), circle = case, square = law,
black ring = selected, black diamond = the question.

```
src/
  main.jsx               entry; global styles (theme.css)
  App.jsx                session routing: Login → Onboarding → Home ↔ Exploration
  api.js                 REST calls + exploreStream() / chatStream() (NDJSON readers)
  theme.css              design tokens (:root) + every style
  pages/
    Login.jsx            dev-only name login
    Onboarding.jsx       one question per step: province tile map, familiarity, goal, topics
    Home.jsx             top: what to search (jurisdiction, federal, cases, laws) and the collection as beads on a
                         map of Canada; bottom: the question, own searches and examples
    Exploration.jsx      tabs (locked until ready), question strip, Ask panel or its rail beside the tabs
  tabs/                  one per exploration tab; all read the same run state
    OverviewTab.jsx      search progress, then: short answer, sources by match, quick questions, what could change it
    FactsPage.jsx        facts beside the legal test, sharing their answers; opened from the Overview, no tab of its own
    CorpusMapTab.jsx     Similar cases: every document by topic, on a map to drag and zoom
    SourcesTab.jsx       filters (shared run.filter), relevance strip + case table (sortable header; length bar, where the matches are), CaseReader
    HubTab.jsx           Case Hub: year, jurisdiction, court, outcome, length, laws in common; a click filters them all
    BoardTab.jsx         My board: charts, quotes and cases kept with "Keep"; copy or print
  components/            reusable UI
    AppHeader.jsx        top bar; ProfileControls (account menu)
    Brand.jsx            wordmark
    TabNav.jsx           the tabs, each with a one-line tip on hover and focus
    QuestionStrip.jsx    the question, what was searched, "Change search", "Under the hood"
    SearchProgress.jsx   progress out of 100% beside the bead map; tabs that are ready to open
    Legend.jsx           one legend style for every page
    KeepButton.jsx       puts something on My board, or takes it off
    FactRows.jsx         FactDot and FactLegend (you said, assumed, not sure)
    LegalTest.jsx        the legal test as a tree that follows the answers; small version for the Overview
    TreeDiagram.jsx      boxes joined by lines, top down (legal test, rules); places from lib/tree.js
    SplitLine.jsx        the movable line between two parts of a page (Home: map and question)
    HubChart.jsx         one Case Hub chart, on the hub or as kept on My board
    ViewBody.jsx         draws any chart or map a view holds
    StatsChart.jsx, VegaChart.jsx  charts the chat makes: counts as bars, and Vega-Lite specs
    Walkthrough.jsx      first visit: one section lit, the rest shaded, a card beside it; steps in lib/walkthrough.js,
                         sections marked with data-guide="<id>"
    ViewDialog.jsx       one chart large, with the sources behind the part you click
    AskRail.jsx          the closed Ask panel: a narrow bar at the right edge
    ChatPanel.jsx        Ask panel: threads, "looking at" context + pin, cited answers, charts in the reply (Keep, Enlarge), Stop, Copy; stays mounted while closed
    map/BeadMap.jsx      one bead per document on a raised map; flat map without WebGL
    map/MapZoom.jsx      zoom in, zoom out and Reset, for both maps
    map/beadScene.js     the three.js scene, loaded on demand
    map/FederalStrip.jsx federal documents of no single province, flat under the map
    ProvinceTiles.jsx    tile map of Canada (onboarding picker)
    primitives.jsx       Dot, Segmented, SourceLinks, Pending, Skeleton, …
    HighlightedText.jsx  document text with passages marked by char offsets (shaded by band) + decision quote; minimap marks
    DemoViz.jsx          agent-built views: comparisons and concept maps by the Demo renderers (window.VizRenderers), rules by RuleTree, the rest by OutlineView
    RuleTree.jsx         a rule and its parts as a diagram, the chosen part below it
    OutlineView.jsx      sequences (and kept legal tests) as numbered steps with their sources beside them; branches fold
    SourceRows.jsx       sources by name and citation (steps, side panel of the drawings)
    Terms.jsx            text with its legal words underlined; a click or hover shows the plain meaning
    TabBoundary.jsx      catches an error inside one tab, so the rest of the app keeps working
    TracePanel.jsx       "Under the hood" drawer (GET /api/traces/{id})
    CaseReader.jsx       Sources' right column: outcome, case card, cites / cited by among the results, full text shaded by band, jump to the decision
    Meta.jsx             metadata row (court, year, citation, …) spaced by CSS gap; no dot dividers
    FilterBar.jsx        relevance, jurisdiction and court level dropdowns, chips for other active filters, "Colour by" switch
    FilterPick.jsx       one filter dropdown; choices without cases stay in the list, greyed out
    OutcomeChip.jsx      a case's outcome: the court's words, coloured by who succeeded
    charts/RelevanceStrip.jsx one tick per case (height = relevance), band lines, weak faded
    charts/MatchPositions.jsx where a case's passages sit in its text, ticks shaded by band (Sources table)
    charts/PlaceMap.jsx       sources by jurisdiction: a bubble per province and colour, click to filter
    charts/YearDots.jsx       a dot per source over the years; 1 to 50 years a column, whichever fits; better matches higher
    charts/NearbyMap.jsx      the Similar cases map
    charts/ChartTip.jsx       the box beside the pointer: name, court, year and one value (Relevance, map)
    charts/ChartDot.jsx       one dot that works with the keyboard and a screen reader
    charts/useDots.js         which dot is nearest to the pointer, for pointing and for clicking
    charts/useWidth.js        element width and height via ResizeObserver, for SVG charts drawn at real size
  lib/                   framework-free logic
    useExplorations.js   hook: runs, active run, explore() streaming, openDemo(), updateRun(), saving
    savedRuns.js         explorations kept in sessionStorage until the tab is closed or the user logs out (savedRuns.test.js)
    useNav.js            hook: page, exploration and tab as steps in the browser history
    exploration.js       run state + applyEvent() reducer (with arrival times) + demoRun() replay
    progress.js          stages, % and tab readiness derived from a run's milestones
    facts.js             fact statuses + answers
    tabs.js              tab ids and labels
    stats.js             documents and passages of a run
    cases.js             cases of a run + facets, filters, counts, colours, legends, outcome labels (cases.test.js)
    profile.js           statutes in common, citation links, passage positions (profile.test.js)
    jurisdiction.js      groups + colours + labels, province tile layout
    selection.js         selection model for diagram items
    storage.js           localStorage wrappers that never throw
    listKeys.js          which choice a key goes to in a filter dropdown (listKeys.test.js)
    outline.js           trees and sequences as nested steps: answers per branch, sources, clean text (outline.test.js)
    canadaMap.js         outlines of the provinces, written by scripts/canada_map.mjs
    beadMap.js           where each document's bead sits on the map of Canada (beadMap.test.js)
    where.js             what a question searches: jurisdiction, federal law, cases, laws (where.test.js)
    hub.js               the Case Hub's charts and their rows (hub.test.js)
    legalTest.js         the legal test as a tree that follows the answers (legalTest.test.js)
    board.js             items kept on My board, and their text for Copy (board.test.js)
    excerpt.js           the start of a passage as a quote
    useCorpusMap.js      hook: every document with its place, fetched once
    useNearQuestion.js   hook: the same, with the question's place
    authority.js         how binding a source is for the user's province; same rules as explore/authority.py,
                         both tested on tests/fixtures/authority_cases.json (authority.test.js)
    coverage.js          note when the collection holds little law from the user's province (coverage.test.js)
    chatText.js          a chat answer as paragraphs, lists, headings and tables; source names; text for Copy (chatText.test.js)
    chatSteps.js         the steps a chat answer reports while it runs (chatSteps.test.js)
    chatScroll.js        where the chat scrolls to, and when the reader has taken over (chatScroll.test.js)
    useKept.js           hook: state of a map (chosen step, folded branches, chosen map) that survives leaving the tab
    useFitBelow.js       hook: how much of the page is above a sticky panel, so the panel fits the screen
    glossary.js          plain meanings of legal words, and finding them in a text (glossary.test.js)
    lawyer.js            "Before you see a lawyer": questions, facts, sources, legal aid links (lawyer.test.js)
    oldLaws.js           Acts since replaced, for the "Older law" label (oldLaws.test.js)
    links.js             name of the site a document link opens (links.test.js)
    nearby.js            Similar cases map: what is shown, zoom and drag, labels, which dot the pointer means, documents close to the question (nearby.test.js)
    useMapView.js        the part of that map on screen: follows the hand, glides to a case, goes back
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
  `run.colorBy`, `run.where`, `run.board`), changed through `updateRun(fn)`, so it survives tab switches and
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
