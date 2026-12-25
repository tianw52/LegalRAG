// Keep something on My board, or take it off.
export default function KeepButton({ item, isKept, onKeep, className = "pill", label = "Keep" }) {
  const kept = isKept(item);
  return (
    <button type="button" className={`${className} ${kept ? "on" : ""}`} aria-pressed={kept} onClick={() => onKeep(item)}>
      {kept ? "✓ Kept" : label}
    </button>
  );
}
