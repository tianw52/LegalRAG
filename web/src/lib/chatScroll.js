const SLACK = 2;

export function questionPosition({ questionTop, scrollHeight, clientHeight }) {
  return Math.round(Math.max(0, Math.min(questionTop, scrollHeight - clientHeight)));
}

export function readerMoved(placed, { scrollTop, scrollHeight, clientHeight }) {
  if (scrollTop > placed + SLACK) return true;
  return scrollTop < placed - SLACK && scrollTop < scrollHeight - clientHeight - SLACK;
}
