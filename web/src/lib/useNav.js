import { useCallback, useEffect, useState } from "react";

export const HOME = { page: "home" };

const current = () => ({ ...(window.history.state?.nav || HOME), jump: 0 });

export function useNav() {
  const [nav, setNav] = useState(current);

  useEffect(() => {
    const onPop = () => setNav(current());
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);

  const go = useCallback((next, { replace = false } = {}) => {
    window.history[replace ? "replaceState" : "pushState"]({ nav: next }, "");
    setNav(next);
  }, []);

  return [nav, go];
}
