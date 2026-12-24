import { useId, useLayoutEffect, useRef, useState } from "react";
import { nextOption } from "../lib/listKeys.js";

export default function FilterPick({ title, items, selected, onSelect }) {
  const id = useId();
  const [open, setOpen] = useState(false);
  const [up, setUp] = useState(false);
  const [at, setAt] = useState(0);
  const buttonRef = useRef(null);
  const listRef = useRef(null);

  const options = [
    { value: null, label: "All" },
    ...items.map((it) => ({ ...it, disabled: !it.count && it.value !== selected })),
  ];
  const chosen = Math.max(0, options.findIndex((o) => o.value === (selected ?? null)));

  useLayoutEffect(() => {
    if (!open) return;
    const box = buttonRef.current.getBoundingClientRect();
    const need = listRef.current.offsetHeight + 8;
    setUp(box.bottom + need > window.innerHeight && box.top > need);
  }, [open]);

  if (!items.length) return null;

  const show = () => {
    setAt(chosen);
    setOpen(true);
  };
  const pick = (i) => {
    setOpen(false);
    if (i !== chosen && options[i] && !options[i].disabled) onSelect(options[i].value);
  };
  const onKeyDown = (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const confirm = e.key === "Enter" || e.key === " ";
    if (!open) {
      if (confirm || e.key === "ArrowDown" || e.key === "ArrowUp") {
        e.preventDefault();
        show();
      }
      return;
    }
    if (e.key === "Tab") return;
    e.preventDefault();
    if (e.key === "Escape") setOpen(false);
    else if (confirm) pick(at);
    else setAt(nextOption(options, at, e.key));
  };

  return (
    <div className={`filter-pick ${selected ? "on" : ""}`}>
      <span className="lbl" id={`${id}-title`} onClick={() => buttonRef.current.focus()}>{title}</span>
      <div className="pick-box">
        <button ref={buttonRef} type="button" className="pick-btn" role="combobox" aria-haspopup="listbox"
          aria-expanded={open} aria-controls={`${id}-list`} aria-labelledby={`${id}-title ${id}-value`}
          aria-activedescendant={open ? `${id}-${at}` : undefined}
          onClick={() => (open ? setOpen(false) : show())} onKeyDown={onKeyDown} onBlur={() => setOpen(false)}>
          <span className="clip" id={`${id}-value`}>{options[chosen].label}</span>
        </button>
        {open && (
          <ul ref={listRef} id={`${id}-list`} role="listbox" aria-labelledby={`${id}-title`} className={`pick-list ${up ? "up" : ""}`}
            onPointerDown={(e) => e.preventDefault()} onMouseDown={(e) => e.preventDefault()}>
            {options.map((o, i) => (
              <li key={o.value ?? ""} id={`${id}-${i}`} role="option" data-value={o.value ?? ""} aria-selected={i === chosen}
                aria-disabled={o.disabled || undefined} className={i === at ? "at" : ""}
                onPointerMove={() => !o.disabled && i !== at && setAt(i)} onClick={() => !o.disabled && pick(i)}>
                {o.color && <i className="dot" style={{ background: o.color }} aria-hidden="true" />}
                <span>{o.label}</span>
                {o.count != null && <span className="pick-count">{o.count}</span>}
              </li>
            ))}
          </ul>
        )}
      </div>
    </div>
  );
}
