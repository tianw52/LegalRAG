import { useEffect, useState } from "react";
import { api } from "../api.js";

let loading = null;

// Every document of the collection with its place (GET /api/corpus_map), fetched once.
// {map, failed}; failed = the server has no map (the pages then work without it).
export function useCorpusMap() {
  const [state, setState] = useState({ map: null, failed: false });
  useEffect(() => {
    let live = true;
    loading ||= api.corpusMap();
    loading.then((map) => live && setState({ map, failed: false })).catch(() => {
      loading = null;
      if (live) setState({ map: null, failed: true });
    });
    return () => { live = false; };
  }, []);
  return state;
}
