import { useEffect, useRef, useState } from "react";
import { cleanDetail, cleanLabel, goTo, numbered, onePath, outline, sourcesOf, splitDetail, stepCount, stepSources } from "../lib/outline.js";
import { makeSelection } from "../lib/selection.js";
import { useKept } from "../lib/useKept.js";
import SourceRows from "./SourceRows.jsx";

const CATEGORY = { grant: "Rule", right: "Right", condition: "Condition", restriction: "Restriction", exception: "Exception" };
const NOTHING = [];
const backed = (i) => i.evidence_ids?.length > 0;
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
const withItem = (list, id) => (list.includes(id) ? list.filter((x) => x !== id) : [...list, id]);

function Item({ item, tag, label, detail, to, result, ui }) {
  const known = backed(item);
  const on = Boolean(ui.choose) && ui.chosen === item.id;
  const Head = known && ui.choose ? "button" : "div";
  return (
    <div className={`ol-item ${result ? "result" : ""} ${on ? "on" : ""}`}>
      <Head className="ol-head" {...(Head === "button" && { type: "button", "aria-pressed": on, onClick: () => ui.choose(item, label, detail) })}>
        {tag && <span className="ol-tag">{tag}</span>}
        <span className="ol-label">{label}</span>
        {detail && known && <span className="ol-detail">{detail}</span>}
        {!known && <span className="ol-detail">No source found for this step</span>}
      </Head>
      {to && (
        <button type="button" className="link small ol-goto" onClick={() => ui.jump(to)}>
          Go to step {to.n}: {to.label}
        </button>
      )}
    </div>
  );
}

function Row({ sources, onOpen, children }) {
  return (
    <div className="ol-row">
      <div className="ol-main">{children}</div>
      {sources.length > 0 && (
        <div className="ol-side">
          <span className="lbl">{sources.length === 1 ? "Source" : "Sources"}</span>
          <SourceRows sources={sources} onOpen={onOpen} />
        </div>
      )}
    </div>
  );
}

const ifWord = (a) => `If ${a.charAt(0).toLowerCase()}${a.slice(1)}`;

function resultTag(answer, factor, outcome) {
  return <><b>{answer ? ifWord(answer) : "Result"}</b>{outcome === "conditional" && !factor && " (depends on the facts)"}</>;
}

function Branch({ branch, from, meaning, remind, ui }) {
  const { node, steps } = branch;
  const folded = ui.folded.includes(node.item.id);
  return (
    <section className="ol-branch">
      <button type="button" className="ol-fold" aria-expanded={!folded} onClick={() => ui.fold(node.item.id)}>
        <span className="ol-fold-name">
          <b>{node.answer ? `${ifWord(node.answer)} to step ${from.n}` : `Also after step ${from.n}`}</b>
          {remind && `: ${cleanLabel(from.node.item.label)}`}
        </span>
        <span className="small ol-fold-act">{folded ? `Show ${plural(stepCount(steps), "step")}` : "Hide"}</span>
      </button>
      {meaning && <p className="ol-meaning">{meaning}</p>}
      {!folded && <Steps list={steps} ui={ui} />}
    </section>
  );
}

function Steps({ list, ui }) {
  let meanings = {};
  return (
    <ol className="ol-steps" start={list[0]?.n}>
      {list.map((step, i) => {
        const { node, results, factor, branches, n } = step;
        const before = meanings;
        const read = (x) => {
          const to = goTo(x.item, ui.places);
          const asked = x.children.filter((c) => !results.includes(c)).map((c) => c.answer);
          return { ...splitDetail(ui.text(x.item.detail), asked, Boolean(to)), to };
        };
        const own = read(node);
        meanings = own.meanings;
        const end = node.item.node_type === "outcome";
        return (
          <li key={node.item.id} data-n={n} data-step={node.item.id} tabIndex={-1}>
            {i > 0 && node.answer && (
              <p className="ol-answer">
                <b>{list[i - 1].factor ? node.answer : ifWord(node.answer)}, go on</b> {before[node.answer]}
              </p>
            )}
            <Row sources={stepSources(node, results, ui.evidenceById)} onOpen={ui.onOpen}>
              <Item item={node.item} label={cleanLabel(node.item.label)} detail={own.text} to={own.to} result={end}
                tag={end ? <b>Result</b> : null} ui={ui} />
              {results.map((r) => {
                const { text, to } = read(r);
                return (
                  <Item key={r.item.id} item={r.item} result ui={ui} detail={text} to={to}
                    label={to?.only ? `Continue with step ${to.n}` : cleanLabel(r.item.label)} tag={resultTag(r.answer, factor, r.item.outcome)} />
                );
              })}
            </Row>
            {branches.map((b, j) => <Branch key={b.node.item.id} branch={b} from={step} remind={j > 0} meaning={own.meanings[b.node.answer]} ui={ui} />)}
          </li>
        );
      })}
    </ol>
  );
}

function Rule({ node, ui }) {
  const category = CATEGORY[node.item.category];
  return (
    <li>
      <Row sources={sourcesOf(node.item.evidence_ids, ui.evidenceById)} onOpen={ui.onOpen}>
        <Item item={node.item} tag={category && <b>{category}</b>} label={cleanLabel(node.item.label)} detail={ui.text(node.item.detail)} ui={ui} />
      </Row>
      {node.children.length > 0 && <ul className="ol-rules">{node.children.map((c) => <Rule key={c.item.id} node={c} ui={ui} />)}</ul>}
    </li>
  );
}

export default function OutlineView({ spec, evidenceById, onSelect, onOpen, chatOpen }) {
  const [chosen, setChosen] = useKept(spec, "chosen", null);
  const [folded, setFolded] = useKept(spec, "folded", NOTHING);
  const [target, setTarget] = useState(null);
  const ref = useRef(null);
  const items = spec.items || [];

  useEffect(() => {
    const step = target && ref.current?.querySelector(`[data-step="${CSS.escape(target.id)}"]`);
    if (!step) return;
    step.scrollIntoView({ block: "start" });
    step.focus({ preventScroll: true });
  }, [target]);

  if (!items.some(backed)) return <p className="muted">Nothing in this map is backed by a source, so it is not shown.</p>;

  const ui = {
    chosen, folded, evidenceById, onOpen,
    text: (detail) => cleanDetail(detail, evidenceById),
    choose: chatOpen && ((item, label, detail) => {
      const next = item.id === chosen ? null : item.id;
      setChosen(next);
      onSelect(next ? makeSelection(label, detail, item.evidence_ids) : null);
    }),
    fold: (id) => setFolded(withItem(folded, id)),
    jump: (place) => {
      setFolded(folded.filter((id) => !place.inside.includes(id)));
      setTarget({ id: place.id });
    },
  };

  if (spec.type === "decision_tree") {
    const roots = outline(items);
    const { lists, places } = numbered(roots);
    ui.places = places;
    return (
      <div className="outline" ref={ref}>
        {lists.map((list) => <Steps key={list[0].node.item.id} list={list} ui={ui} />)}
        {onePath(roots) && <p className="small muted">This map follows one line of answers. The other answers are not shown.</p>}
      </div>
    );
  }
  if (spec.type === "statute_tree") {
    return <div className="outline"><ul className="ol-rules top">{outline(items).map((n) => <Rule key={n.item.id} node={n} ui={ui} />)}</ul></div>;
  }
  return (
    <div className="outline">
      <ol className="ol-steps">
        {items.filter(backed).map((it, i) => (
          <li key={it.id || i} data-n={i + 1}>
            <Row sources={sourcesOf(it.evidence_ids, evidenceById)} onOpen={onOpen}>
              <Item item={{ ...it, id: it.id || String(i) }} ui={ui} tag={spec.type === "timeline" && it.date_label ? <b>{it.date_label}</b> : null}
                label={cleanLabel(it.label || it.event || it.location_name)} detail={ui.text(it.description)} />
            </Row>
          </li>
        ))}
      </ol>
    </div>
  );
}
