import { useEffect, useState } from "react";
import { api } from "../api.js";
import { useCorpusMap } from "./useCorpusMap.js";

const places = new Map(); // question → where it sits among the documents

// The collection map and the question's place on it: {map, failed, question}.
export function useNearQuestion(run) {
  const { map, failed } = useCorpusMap();
  const ask = run.query?.reformulated || (run.done ? run.question : "");
  const [question, setQuestion] = useState(places.get(ask) || null);
  useEffect(() => {
    let live = true;
    setQuestion(places.get(ask) || null);
    if (map && ask && !places.has(ask)) {
      api.locateQuestion(ask).then((r) => {
        places.set(ask, r);
        if (live) setQuestion(r);
      }).catch(() => {});
    }
    return () => { live = false; };
  }, [map, ask]);
  return { map, failed, question };
}
