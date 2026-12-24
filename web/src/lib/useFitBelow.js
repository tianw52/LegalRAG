import { useLayoutEffect } from "react";

export function useFitBelow(ref, active, name) {
  useLayoutEffect(() => {
    const el = ref.current;
    if (!active || !el) return undefined;
    const fit = () => {
      const top = el.parentElement.getBoundingClientRect().top + el.parentElement.clientTop;
      const above = Math.max(0, Math.ceil(top));
      el.style.setProperty(name, `${above}px`);
    };
    fit();
    const sizes = new ResizeObserver(fit);
    sizes.observe(el.parentElement);
    sizes.observe(document.body);
    window.addEventListener("scroll", fit, { passive: true });
    window.addEventListener("resize", fit);
    return () => {
      sizes.disconnect();
      window.removeEventListener("scroll", fit);
      window.removeEventListener("resize", fit);
    };
  }, [ref, active, name]);
}
