// The walkthrough for new users (components/Walkthrough.jsx): what each step says, when a part
// starts by itself, and where its card goes.  A step lights the element with data-guide="<id>".
import { readStored, writeStored } from "./storage.js";

const GAP = 20; // between the lit section and the card
const MARGIN = 16; // the card's distance from the window's edges

export const homeSteps = (hasProvince) => [
  { id: "ask", side: "above", title: "Ask in your own words", text: "Describe what happened, as you would tell a friend. You don't need legal terms." },
  {
    id: "where", side: "right", title: "Choose where to search",
    text: hasProvince ? "We start with your province and federal law. You can change that here." : "We start with all of Canada. You can choose one province here.",
  },
  { id: "examples", side: "above", title: "Not sure what to ask?", text: "Open an example to see a finished result. Or skip this and ask your own question.", action: "Open an example" },ter
];

export const RESULT_STEPS = [
  { id: "answer", side: "right", title: "Start with the short answer", text: "Sums up what the sources say. It is general information, not legal advice." },
  { id: "sources", side: "right", title: "See what it is based on", text: "Each bar is a case or a law. Click one to see a quote from it." },
  { id: "facts", side: "left", title: "Tell us what is true for you", text: "These additional confirmation could change the answer. Choose Not sure to move on." },
  { id: "tabs", side: "below", pad: 6, title: "Look closer", text: "Find similar cases, read the sources, compare them in Case Hub, and keep what matters on My board." },
  { id: "chat", side: "left", pad: 0, title: "Ask about anything here", text: "Open this on any tab. Answers link to your sources." },
];

// Each part ("home", "result") starts by itself once per user in this browser.
const key = (userId, part) => `legalrag.walkthrough.${userId}.${part}`;
export function firstTime(userId, part) {
  if (readStored(key(userId, part))) return false;
  writeStored(key(userId, part), "1");
  return true;
}
export const showAgain = (userId, part) => writeStored(key(userId, part), null);

// The lit area: the section and `pad` around it, as far as the window shows it.
export function litArea(rect, pad, view) {
  const x = Math.max(0, rect.x - pad);
  const y = Math.max(0, rect.y - pad);
  return {
    x, y,
    w: Math.max(0, Math.min(view.w, rect.x + rect.width + pad) - x),
    h: Math.max(0, Math.min(view.h, rect.y + rect.height + pad) - y),
  };
}

const clamp = (v, lo, hi) => Math.max(lo, Math.min(v, hi));

// Where the card goes: on the side the step asks for, else on any side with room, else at the
// bottom of the window.  `arrow` is the arrow's place along the card's edge, null without one.
export function placeCard(lit, card, view, side) {
  const room = {
    right: view.w - lit.x - lit.w, left: lit.x,
    below: view.h - lit.y - lit.h, above: lit.y,
  };
  const beside = (s) => s === "right" || s === "left";
  const fits = (s) => room[s] >= (beside(s) ? card.w : card.h) + GAP + MARGIN;
  const at = [side, "right", "left", "below", "above"].find(fits);
  const inX = (x) => clamp(x, MARGIN, view.w - card.w - MARGIN);
  const inY = (y) => clamp(y, MARGIN, view.h - card.h - MARGIN);
  if (!at) return { side: null, x: inX(lit.x), y: inY(view.h), arrow: null };
  const x = at === "right" ? lit.x + lit.w + GAP : at === "left" ? lit.x - card.w - GAP : inX(lit.x);
  const y = at === "below" ? lit.y + lit.h + GAP : at === "above" ? lit.y - card.h - GAP : inY(lit.y);
  const point = beside(at) ? lit.y + Math.min(32, lit.h / 2) - y : lit.x + Math.min(32, lit.w / 2) - x;
  return { side: at, x, y, arrow: clamp(point, 16, (beside(at) ? card.h : card.w) - 16) };
}

// How far to scroll so that the section and its card can both be seen; 0 when they already can.
export function scrollFor(rect, card, view) {
  const top = GAP + MARGIN;
  const tall = rect.height > view.h && rect.y < view.h / 2; // the Ask bar is as tall as the page
  const seen = rect.y >= 0 && (tall || rect.y + rect.height <= view.h);
  const beside = Math.max(rect.x, view.w - rect.x - rect.width) >= card.w + GAP + MARGIN;
  const stacked = Math.max(rect.y, view.h - rect.y - rect.height) >= card.h + GAP + MARGIN;
  return seen && (beside || stacked) ? 0 : rect.y - top;
}
