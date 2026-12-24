export default function SourceRows({ sources, onOpen }) {
  return (
    <ul className="source-rows">
      {sources.map((s) => (
        <li key={s.key}>
          {s.question ? <span>Your question</span>
            : <button type="button" className="link" onClick={() => onOpen(s.ids[0])}>{s.name}</button>}
          {(s.about || s.only) && <span className="small muted">{[s.about, s.only && `only for "${s.only}"`].filter(Boolean).join(", ")}</span>}
        </li>
      ))}
    </ul>
  );
}
