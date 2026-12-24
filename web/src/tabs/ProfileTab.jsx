// Case profile: what kind of cases these are.  Charts approved on the review page
// (docs/proposals/metadata_charts.src.html), one panel each:
//
//   P1 Length          dot strip of word counts, log scale        click a dot: open the case
//   P3 Court level     ladder in hierarchy order, a square a case  click a level: filter
//   P4 Statutes        ranked bars of statutes named by ≥ 2 cases  click a bar: filter
//   P5 Most cited      ranked bars, open a row for who cites it     click a name: open the case
//   P6 Who v. whom     4 × 4 party-type grid with counts           click a cell: filter
//
// Layout: two columns, the compact charts (length, court level, parties) on the left and
// the lists with long names (statutes, most cited) on the wider right; one column when
// the tab is under 960px (container query on .profile-wrap, so it follows the Ask panel).
//
// Every panel follows the shared filters and "Colour by" (run.filter, run.colorBy).  The
// data comes from the case cards (lib/profile.js); a run without cards says so.
// Relevance over time (P7) is the Timeline tab; cites / cited by (P5 B) is in the reader.
import ColorLegend from "../components/ColorLegend.jsx";
import FilterBar from "../components/FilterBar.jsx";
import CourtLadder from "../components/charts/CourtLadder.jsx";
import LengthStrip from "../components/charts/LengthStrip.jsx";
import MostCited from "../components/charts/MostCited.jsx";
import PartyGrid from "../components/charts/PartyGrid.jsx";
import StatuteBars from "../components/charts/StatuteBars.jsx";
import { Pending, TabHead } from "../components/primitives.jsx";
import { caseColor, colorLegend, filterCases, hasOutcomes, runCases } from "../lib/cases.js";
import { citationLinks, courtLadder, lengths, mostCited, partyGrid, shortCount, statutesInCommon } from "../lib/profile.js";
import { runPassages } from "../lib/stats.js";

export default function ProfileTab({
  run, province, provinceLabel, openEvidence, filter, setFilter, colorBy, setColorBy,
}) {
  const all = runCases(run);
  const topic = run.plan?.topic || "Case profile";
  if (!runPassages(run).length) {
    return <><TabHead title={topic} /><section className="band"><Pending label="Retrieving sources…" /></section></>;
  }
  if (!all.some((c) => c.card)) {
    return (
      <>
        <TabHead title={topic} />
        <section className="band">
          <p className="lead">No case profile for this exploration.</p>
          <p className="muted">The profile comes from the case cards, which this run didn't load (an older example, or the cards index is missing).</p>
        </section>
      </>
    );
  }

  const opts = { province, provinceLabel };
  const cases = filterCases(all, filter, opts);
  const outcomes = hasOutcomes(all);
  const by = outcomes ? colorBy : "jurisdiction";
  const colorFor = (c) => caseColor(c, by, province);
  const open = (c) => openEvidence(c.evidence_ids[0]);
  const toggle = (key) => (value) => setFilter({ ...filter, [key]: value });

  const length = lengths(cases);
  const ladder = courtLadder(cases);
  const statutes = statutesInCommon(cases);
  const cited = mostCited(cases);
  const links = citationLinks(cases);
  const parties = partyGrid(cases.filter((c) => c.doc_type === "case"));
  const decisions = cases.filter((c) => c.doc_type === "case").length;
  const legend = colorLegend(cases, by, opts);

  return (
    <>
      <TabHead title={topic}>
        <dl className="head-stats">
          <div><dt className="lbl">Sources</dt><dd className="disp h-m">{cases.length}</dd></div>
          <div><dt className="lbl">Median length</dt><dd className="disp h-m">{length.median ? shortCount(length.median) : "n/a"}</dd></div>
          <div><dt className="lbl">Citing each other</dt><dd className="disp h-m">{links.count}</dd></div>
        </dl>
      </TabHead>
      <FilterBar filter={filter} onFilter={setFilter} provinceLabel={provinceLabel}
        colorBy={colorBy} onColorBy={outcomes ? setColorBy : null} />

      {cases.length === 0 ? (
        <section className="band">
          <p className="muted">No case matches these filters. <button type="button" className="link" onClick={() => setFilter({})}>Clear filters</button></p>
        </section>
      ) : (
        <div className="profile-wrap">
          <div className="profile">
            <div className="profile-col">
              <Panel title="Length of each decision" question="How much reading is this, and which are the long, full decisions?"
                caption="One dot per source on a log scale of words; the dashed tick is the median. Click a dot to read it.">
                {length.cases.length ? (
                  <>
                    <LengthStrip cases={length.cases} median={length.median} colorFor={colorFor} onOpen={open} />
                    <ColorLegend items={legend} />
                  </>
                ) : <p className="muted small">No word counts for these sources.</p>}
              </Panel>

              <Panel title="Court level" question="Binding authority, or first-instance and tribunal decisions?"
                caption="Levels in hierarchy order, one square per decision. Click a level to filter all views to it.">
                {decisions ? (
                  <>
                    <CourtLadder rows={ladder} selected={filter.court_level ?? null} onLevel={toggle("court_level")}
                      colorFor={colorFor} onOpen={open} />
                    <ColorLegend items={legend} />
                  </>
                ) : <p className="muted small">No court decisions among these sources.</p>}
              </Panel>

              <Panel title="Who against whom" question="People against the government, against companies, or private disputes?"
                caption={`First-named party (rows) against second-named party (columns) in the case name, for ${parties.known} of ${decisions} decisions; darker = more cases. Party types are guessed from the names, and the first-named party is not always the side that brought the case. Click a cell to filter.`}>
                {parties.known ? (
                  <PartyGrid grid={parties} selected={filter.parties ?? null} onPair={toggle("parties")} />
                ) : <p className="muted small">No case names of the form "A v. B" here.</p>}
              </Panel>
            </div>
            <div className="profile-col">
              <Panel title="Statutes in common" question="Which laws govern this issue?"
                caption={`Statutes named in at least 2 of these ${cases.length} sources; bar length = number of sources naming it. Click one to filter all views to them.`}>
                {statutes.length ? (
                  <StatuteBars rows={statutes} total={cases.length} selected={filter.statute ?? null} onStatute={toggle("statute")} />
                ) : <p className="muted small">No statute is named by two or more of these sources.</p>}
              </Panel>

              <Panel title="Most cited by these results" question="Which case is the authority the others rely on?"
                caption="Sources cited by at least one other source here, by how many cite them. Open a row to see which; the case reader lists cites and cited by for every case.">
                {cited.length ? (
                  <MostCited rows={cited} total={cases.length} colorFor={colorFor} onOpen={open} />
                ) : <p className="muted small">None of these sources cites another one of them.</p>}
              </Panel>
            </div>
          </div>
        </div>
      )}
    </>
  );
}

function Panel({ title, question, caption, children }) {
  return (
    <section className="profile-panel" aria-label={title}>
      <header className="profile-panel-head">
        <h2 className="lbl">{title}</h2>
        <p className="small">{question}</p>
      </header>
      {children}
      <p className="small muted profile-caption">{caption}</p>
    </section>
  );
}
