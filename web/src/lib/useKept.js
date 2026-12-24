import { useCallback, useState } from "react";

const kept = new WeakMap();

export function useKept(owner, name, first) {
  const read = () => ({ owner, value: kept.get(owner)?.[name] ?? first });
  const [state, setState] = useState(read);
  const now = state.owner === owner ? state : read();
  if (now !== state) setState(now);
  const keep = useCallback((value) => {
    if (owner) kept.set(owner, { ...kept.get(owner), [name]: value });
    setState({ owner, value });
  }, [owner, name]);
  return [now.value, keep];
}
