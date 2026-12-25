// Small presentational building blocks shared across pages and tabs.

export function Dot({ color, size = 8 }) {
  return <i className="dot" style={{ width: size, height: size, background: color }} />;
}

// Text-only segmented control (underline marks the active option).
export function Segmented({ options, value, onChange, label }) {
  return (
    <div className="segmented" role="group" aria-label={label}>
      {options.map((o) => (
        <button
          key={o.value}
          type="button"
          className={`seg ${o.value === value ? "on" : ""}`}
          aria-pressed={o.value === value}
          onClick={() => onChange(o.value)}
        >
          {o.color && <Dot color={o.color} />}
          {o.label}
        </button>
      ))}
    </div>
  );
}

// Evidence ids rendered as links that open the passage in the Sources tab.
export function SourceLinks({ ids, onOpen }) {
  const shown = (ids || []).filter((id) => id !== "q");
  const fromQuestion = (ids || []).includes("q");
  if (!shown.length && !fromQuestion) return null;
  return (
    <span className="srcs">
      {fromQuestion && <span className="src muted">your question</span>}
      {shown.map((id) => (
        <button key={id} type="button" className="src" onClick={() => onOpen(id)}>
          {id}
        </button>
      ))}
    </span>
  );
}

export function Pending({ label = "Generating…" }) {
  return (
    <div className="pending" role="status">
      <span className="pulse" /> {label}
    </div>
  );
}

// Page title band of a tab: the exploration's topic + tab-specific figures.
export function TabHead({ title, children }) {
  return (
    <section className="tab-head">
      <h1 className="disp h-xl">{title}</h1>
      {children && <div className="tab-head-side">{children}</div>}
    </section>
  );
}

// Placeholder lines while text is being generated.
export function Skeleton({ widths = [92, 78, 60] }) {
  return (
    <div className="skel-lines" aria-hidden="true">
      {widths.map((w, i) => <div key={i} className="skel" style={{ width: `${w}%` }} />)}
    </div>
  );
}
