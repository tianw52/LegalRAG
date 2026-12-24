import { useEffect, useRef, useState } from "react";

export default function VegaChart({ spec, onSelect }) {
  const ref = useRef(null);
  const [error, setError] = useState(null);
  const select = useRef(onSelect);
  select.current = onSelect;
  const vega = spec?.vega_lite;

  useEffect(() => {
    if (!vega || !ref.current) return undefined;
    let embedded = null;
    let cancelled = false;
    setError(null);
    const body = { ...vega };
    delete body.title;
    const font = getComputedStyle(ref.current).fontFamily;
    if (font) body.config = { ...body.config, font };
    import("vega-embed")
      .then(({ default: embed }) => embed(ref.current, body, { actions: false, renderer: "svg" }))
      .then((result) => {
        if (cancelled) {
          result.finalize();
          return;
        }
        embedded = result;
        result.view.addEventListener("click", (_event, item) => {
          const row = item?.datum;
          if (!row || !row.evidence_ids?.length) return;
          const label = row.group ? `${row.category}, ${row.group}` : String(row.category);
          select.current?.({ label, count: row.count, citations: row.citations || [], evidence_ids: row.evidence_ids });
        });
      })
      .catch((err) => !cancelled && setError(String(err?.message || err)));
    return () => {
      cancelled = true;
      embedded?.finalize();
    };
  }, [vega]);

  if (!vega) return <p className="muted">No chart to show.</p>;
  return (
    <div className="vega-chart">
      <div ref={ref} className="vega-chart-body" role="img" aria-label={vega.title || "Chart"} hidden={Boolean(error)} />
      {error && <p className="muted">The chart could not be drawn: {error}</p>}
      <p className="small muted stats-note">
        {spec.total_cases} distinct {spec.noun || "case"}{spec.total_cases === 1 ? "" : "s"} in this exploration's sources.{" "}
        {spec.note && `${spec.note[0].toUpperCase()}${spec.note.slice(1)}. `}
        {spec.designed
          ? "The assistant chose what to compare; every value was computed by code from the case cards."
          : spec.from_cards
          ? "Counted by code from the case cards (outcomes were read from each decision by a language model)."
          : "Counted by code from the sources' metadata."}
      </p>
    </div>
  );
}
