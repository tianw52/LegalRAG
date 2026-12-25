// The documents and passages of one exploration run.  Documents come from the server's
// case_landscape view.
export function runDocuments(run) {
  return run?.views?.case_landscape?.spec?.documents || [];
}

export function runPassages(run) {
  return (run?.evidence || []).filter((e) => e.kind === "passage");
}
