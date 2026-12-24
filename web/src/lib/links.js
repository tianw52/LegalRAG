const NAMES = [
  [/(^|\.)canlii\.(org|ca)$/, "CanLII"],
  [/(^|\.)lexis\.com$/, "Lexis (paid)"],
  [/(^|\.)westlaw\.com$/, "Westlaw (paid)"],
  [/(^|\.)vlex\.com$/, "vLex (paid)"],
];

export function siteOf(url) {
  let host;
  try {
    const at = new URL(url);
    if (!/^https?:$/.test(at.protocol)) return null;
    host = at.hostname;
  } catch {
    return null;
  }
  return NAMES.find(([known]) => known.test(host))?.[1] || host.replace(/^www\./, "");
}
