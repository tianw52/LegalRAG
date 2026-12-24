import numpy as np

from legalrag.explore import semantic


def chunk(start, vec, doc="d1", text="t"):
    return {"doc_id": doc, "chunk_id": f"{doc}-{start}", "char_start": start, "char_end": start + 10,
            "text": text, "embedding": vec}


def test_relevance_ranks_parts_within_the_case():
    q = [1.0, 0.0]
    parts = semantic.chunk_relevance([chunk(0, [0, 1]), chunk(10, [1, 0]), chunk(20, [1, 1])], q)
    assert [p["start"] for p in parts] == [0, 10, 20]
    assert [p["level"] for p in parts] == [0.0, 1.0, 0.5]
    assert parts[1]["score"] == 1.0


def test_relevance_skips_chunks_without_vectors():
    assert semantic.chunk_relevance([{"char_start": 0, "char_end": 5, "embedding": None}], [1, 0]) == []


def test_best_pair_finds_the_closest_passages():
    a = [chunk(0, [1, 0], text="about rent"), chunk(10, [0, 1], text="about notice")]
    b = [chunk(0, [0.1, 1], "d2", text="notice period")]
    pair = semantic.best_pair(a, b)
    assert pair["this"]["text"] == "about notice" and pair["other"]["text"] == "notice period"


def test_similar_excludes_the_case_itself_and_orders_by_closeness():
    cv = semantic.CaseVectors(["a", "b", "c"], np.array([[1, 0], [0.9, 0.1], [0, 1]]), np.zeros((3, 2)))
    near = cv.similar("a", 2)
    assert [d for d, _ in near] == ["b", "c"]
    assert cv.similar("unknown") == []


def test_locate_sits_near_the_closest_cases():
    xy = np.array([[0.0, 0.0], [1.0, 1.0], [0.1, 0.0]])
    cv = semantic.CaseVectors(["a", "b", "c"], np.array([[1, 0], [0, 1], [0.95, 0.05]]), xy)
    spot = cv.locate([1, 0], k=3)
    assert spot["x"] < 0.2 and spot["y"] < 0.2 and spot["nearest"][0]["doc_id"] == "a"


def test_save_and_load_keep_ids_positions_and_metadata(tmp_path):
    cv = semantic.CaseVectors(["a", "b"], np.eye(2), np.array([[0, 0], [1, 1]]), {"a": {"case_name": "A v B"}})
    cv.save(tmp_path / "cv.npz")
    back = semantic.CaseVectors.load(tmp_path / "cv.npz")
    assert back.doc_ids == ["a", "b"] and back.meta["a"]["case_name"] == "A v B"
    assert np.allclose(back.xy, cv.xy)
    assert semantic.CaseVectors.load(tmp_path / "missing.npz") is None


def test_build_averages_chunks_per_document_and_lays_them_out():
    rng = np.random.default_rng(0)
    chunks = [{"doc_id": f"d{i % 12}", "embedding": rng.normal(size=8).tolist(), "case_name": f"Case {i % 12}"}
              for i in range(48)]
    cv = semantic.build_case_vectors(chunks)
    assert len(cv.doc_ids) == 12 and cv.xy.shape == (12, 2)
    assert cv.xy.min() >= 0 and cv.xy.max() <= 1
    assert cv.meta["d3"]["case_name"] == "Case 3"


def test_passage_similarity_scores_each_chunk():
    s = semantic.passage_similarity([1, 0], {"x": [1, 0], "y": [0, 1], "z": None})
    assert s == {"x": 1.0, "y": 0.0}


def test_landmarks_name_an_area_only_when_most_documents_there_name_the_law():
    here = [[0.1 + 0.001 * i, 0.1] for i in range(8)]
    there = [[0.9, 0.5 + 0.001 * i] for i in range(8)]
    names = [["Divorce Act"]] * 7 + [[]] + [["Rare Act"]] * 2 + [[]] * 6
    marks = semantic.landmarks(np.array(here + there), names)
    assert [m["label"] for m in marks] == ["Divorce Act"]
    assert marks[0]["count"] == 7 and marks[0]["of"] == 8 and abs(marks[0]["x"] - 0.103) < 0.001
    assert semantic.landmarks(np.zeros((0, 2)), []) == []
