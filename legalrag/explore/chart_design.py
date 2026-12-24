"""Charts the chat model designs itself (the ``design_chart`` tool).

``charts.py`` draws counts by one or two fields from fixed templates.  Here the model
composes the chart: any field on x, y, colour and size, a mark, and a statistic.  It still
never writes a number: code builds one row per case from the sources and the case cards,
computes every count, median and average, and draws the result with the site's theme and
the same colour per value as every other chart.

    table = case_table(passages, cards)
    chart = design(table, Design(x="year", y="word_count", color="court_level"))
    chart["vega_lite"], chart["text"], chart["title"]

``DesignError`` messages go back to the model, so they say what to change.
"""

from __future__ import annotations

import statistics
from collections import Counter
from dataclasses import dataclass
from typing import Any

from legalrag.explore import charts, stats
from legalrag.explore.schemas import Evidence

FIELDS: dict[str, tuple[str, str]] = {
    "case": ("Case", "category"),
    "court": ("Court", "category"),
    "court_level": ("Court level", "category"),
    "jurisdiction": ("Jurisdiction", "category"),
    "outcome": ("Outcome", "category"),
    "succeeded": ("Who the result favours", "category"),
    "decade": ("Decade", "category"),
    "first_party": ("First-named party", "category"),
    "second_party": ("Second-named party", "category"),
    "self_represented": ("Self-represented party mentioned", "category"),
    "statute": ("Statute named", "list"),
    "year": ("Decision year", "number"),
    "word_count": ("Decision length (words)", "number"),
    "cited_count": ("Decisions cited", "number"),
    "relevance": ("Relevance to the question", "number"),
}
MARKS = ("auto", "bar", "point", "line", "heatmap", "tick")
STATS = ("median", "mean", "min", "max")
ORDER: dict[str, list[str]] = charts.NATURAL_ORDER
PARTY_LABEL = {"individual": "Individual", "government": "Government", "organization": "Organization",
               "anonymized": "Name withheld"}
MAX_CATEGORIES = 12
MAX_COLORS = 6
MAX_CASE_ROWS = 20
MIN_CASES = charts.MIN_CASES
BINS = 6
TEXT_ROWS = 24


class DesignError(ValueError):
    """The design cannot be drawn; the message says how to change it."""


@dataclass
class Design:
    x: str
    y: str | None = None
    color: str | None = None
    size: str | None = None
    mark: str = "auto"
    stat: str | None = None


def _yes_no(value: Any) -> str:
    return "Yes" if value else "No"


def case_table(passages: list[Evidence], cards: dict[str, dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """One row per distinct case; a value that is not known is missing, never guessed."""
    cards = cards or {}
    out: dict[str, dict[str, Any]] = {}
    for ev in stats.case_passages(passages):
        row = out.get(ev.doc_id)
        if row is None:
            card = cards.get(ev.doc_id) or {}
            parties = card.get("parties") or {}
            row = out[ev.doc_id] = {
                "case": ev.case_name or ev.citation or ev.doc_id,
                "citation": ev.citation or ev.case_name or ev.doc_id,
                "court": ev.court,
                "jurisdiction": stats._jurisdiction_label(ev.jurisdiction) if ev.jurisdiction else None,
                "year": ev.year,
                "decade": f"{ev.year // 10 * 10}s" if ev.year else None,
                "relevance": None,
                "evidence_ids": [],
            }
            if card:
                row.update({
                    "court_level": stats._card_value(card, "court_level"),
                    "outcome": stats._card_value(card, "outcome"),
                    "succeeded": stats._card_value(card, "succeeded"),
                    "word_count": card.get("word_count"),
                    "cited_count": card.get("cited_count"),
                    "first_party": PARTY_LABEL.get((parties.get("first") or {}).get("type")),
                    "second_party": PARTY_LABEL.get((parties.get("second") or {}).get("type")),
                    "self_represented": _yes_no(card.get("self_represented")),
                    "statute": [s["label"] if isinstance(s, dict) else str(s) for s in card.get("statutes") or []],
                })
        row["evidence_ids"].append(ev.evidence_id)
        if ev.rerank_score is not None:
            row["relevance"] = round(max(row["relevance"] or 0.0, float(ev.rerank_score)), 3)
    return list(out.values())


def available(table: list[dict[str, Any]]) -> list[str]:
    """Fields with a value for at least one case."""
    return [f for f in FIELDS if any(r.get(f) not in (None, "", []) for r in table)]


def _kind(name: str) -> str:
    return FIELDS[name][1]


def _label(name: str) -> str:
    return FIELDS[name][0]


def _low(name: str) -> str:
    return _label(name)[0].lower() + _label(name)[1:]


def _check(d: Design, table: list[dict[str, Any]]) -> None:
    have = available(table)
    for role in ("x", "y", "color", "size"):
        name = getattr(d, role)
        if name is None:
            continue
        if name not in FIELDS:
            raise DesignError(f"unknown field {name!r} for {role}; fields: {', '.join(have)}. If none of them "
                              "is what the user asks for, tell the user this data is not available")
        if name not in have:
            raise DesignError(f"no value of {name} is known for these cases; fields with values: {', '.join(have)}")
    if d.mark not in MARKS:
        raise DesignError(f"unknown mark {d.mark!r}; use one of: {', '.join(MARKS)}")
    if d.stat is not None and d.stat not in STATS:
        raise DesignError(f"unknown stat {d.stat!r}; use one of: {', '.join(STATS)}")
    used = [n for n in (d.x, d.y, d.color) if n]
    if len(set(used)) != len(used):
        raise DesignError("x, y and color must be different fields")
    if d.size and _kind(d.size) != "number":
        raise DesignError("size must be a number field: " + ", ".join(f for f in have if _kind(f) == "number"))
    if d.color and _kind(d.color) == "number":
        raise DesignError("color must be a category; put the number on x, y or size")
    if d.color == "case":
        raise DesignError("a colour per case is unreadable; colour by court_level, outcome or jurisdiction")
    if d.x == "case" and d.y is None:
        raise DesignError("every case counts once; add a number as y (word_count, year) or count another field")
    if d.x == "case" and d.color and _kind(d.color) == "list":
        raise DesignError("one case can name several statutes; colour by court_level, outcome or jurisdiction")
    if sum(_kind(n) == "list" for n in used) > 1:
        raise DesignError("use statute once")


def _explode(table: list[dict[str, Any]], d: Design) -> list[dict[str, Any]]:
    """A case that names several statutes gives one row per statute."""
    name = next((n for n in (d.x, d.y, d.color) if n and _kind(n) == "list"), None)
    if name is None:
        return table
    return [{**r, name: v} for r in table for v in dict.fromkeys(r.get(name) or [])]


def _levels(rows: list[dict[str, Any]], name: str, limit: int) -> list[str]:
    """Category values in drawing order: a natural order where there is one, else most cases first."""
    n: dict[str, int] = {}
    for r in rows:
        n[r[name]] = n.get(r[name], 0) + 1
    if name == "decade":
        return sorted(n)[-limit:]
    top = sorted(n, key=lambda v: (v == stats.UNKNOWN, -n[v], str(v)))
    if _kind(name) == "list" and sum(c > 1 for c in n.values()) >= 3:
        top = [v for v in top if n[v] > 1]
    top = top[:limit]
    if name in ORDER:
        rank = {v: i for i, v in enumerate(ORDER[name])}
        top.sort(key=lambda v: rank.get(v, 99))
    return top


def _fmt(v: float) -> str:
    return f"{v:,.0f}" if abs(v) >= 10 or float(v).is_integer() else f"{v:.2f}"


def _num(name: str, v: float) -> str:
    return str(int(v)) if name == "year" else _fmt(v)


def _bins(values: list[float], name: str) -> list[tuple[float, float, str]]:
    """Round bin edges covering the values."""
    ranked = sorted(values)
    lo, end = ranked[0], ranked[-1]
    hi = ranked[min(len(ranked) - 1, int(0.9 * len(ranked)))]
    raw = (hi - lo) / BINS or 1
    mag = 10 ** (len(str(int(raw))) - 1) if raw >= 1 else 10 ** -2
    step = next((m * mag for m in (1, 2, 5, 10) if m * mag >= raw), raw)
    if name == "year":
        step = max(1, round(step))
    start = lo // step * step
    out = []
    while start <= hi:
        out.append((start, start + step, f"{_num(name, start)} to {_num(name, start + step)}"))
        start += step
    if end >= start:
        out.append((start, float("inf"), f"{_num(name, start)} or more"))
    return out


def _axis_number(name: str) -> dict[str, Any]:
    zero = name in ("word_count", "cited_count", "relevance")
    return {"type": "quantitative", "title": _label(name).upper(),
            "scale": {"zero": zero, "nice": name != "year"},
            "axis": {"grid": True, "tickCount": 6, "offset": 8, "format": "d" if name == "year" else (".1f" if name == "relevance" else ",d")}}


def _group(rows: list[dict[str, Any]], keys: list[str]) -> dict[tuple, list[dict[str, Any]]]:
    groups: dict[tuple, list[dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    return groups


def _behind(members: list[dict[str, Any]]) -> dict[str, Any]:
    """What a click on the mark opens."""
    return {"evidence_ids": [e for m in members for e in m["evidence_ids"]],
            "citations": [m["citation"] for m in members]}


def design(table: list[dict[str, Any]], d: Design) -> dict[str, Any]:
    """{"title", "vega_lite", "text", "total_cases", "mark", "note"} for a design; DesignError if it can't be drawn."""
    _check(d, table)
    if d.y is None and _kind(d.x) == "number" and d.mark in ("point", "tick") and not d.color:
        d = Design(x=d.x, y=None, mark="bar")
    numeric_y = d.y is not None and _kind(d.y) == "number"
    if d.y and not numeric_y and _kind(d.x) == "number":
        d = Design(x=d.y, y=d.x, color=d.color, size=d.size, mark=d.mark, stat=d.stat)
        numeric_y = True

    used = [n for n in (d.x, d.y, d.color, d.size) if n]
    rows = [{**r, **{n: r.get(n) or stats.UNKNOWN for n in used if _kind(n) == "category"}} for r in _explode(table, d)]
    rows = [r for r in rows if all(r.get(n) is not None for n in used)]
    cases = {r["citation"] for r in rows}
    if len(cases) < MIN_CASES:
        raise DesignError(f"only {len(cases)} of these cases have values for {', '.join(used)}; "
                          "say what is known in words instead")
    notes = []
    if len(cases) < len(table):
        notes.append(f"{len(table) - len(cases)} of {len(table)} cases left out (no value)")
    if d.x == "case":
        rows = _named_apart(rows)
        if len(rows) > MAX_CASE_ROWS and numeric_y:
            notes.append(f"the {MAX_CASE_ROWS} highest of {len(rows)} cases")
            rows = sorted(rows, key=lambda r: -r[d.y])[:MAX_CASE_ROWS]
    if d.stat and numeric_y and _kind(d.x) == "number":
        notes.append(f"one mark per case, no {d.stat}")
    for name, limit in ((d.x, MAX_CATEGORIES), (d.y, MAX_CATEGORIES), (d.color, MAX_COLORS)):
        if name and _kind(name) != "number" and name != "case":
            keep = _levels(rows, name, limit)
            total = len({r[name] for r in rows})
            if total > len(keep):
                notes.append(f"the {len(keep)} most common of {total} {_low(name)} values")
                rows = [r for r in rows if r[name] in keep]

    colors = _levels(rows, d.color, MAX_COLORS) if d.color else []
    rows = [r for r in rows if not d.color or r[d.color] in colors]
    color = {"color": {"field": "group", "type": "nominal", "title": _label(d.color).upper(), "sort": colors,
                       "scale": {"domain": colors, "range": charts.colors_for(colors)}}} if d.color else {}
    if not numeric_y and d.y is not None:
        out = _heatmap(rows, d)
    elif numeric_y and _kind(d.x) == "number":
        out = _scatter(rows, d, color)
    elif numeric_y and d.x != "case" and (d.stat or d.mark == "bar"):
        out = _summary(rows, d, colors, color)
    elif numeric_y:
        out = _strip(rows, d, color)
    else:
        out = _counts(rows, d, colors, color)
    vega = {"$schema": charts.SCHEMA, "title": out["title"], "width": "container", "background": None,
            "autosize": {"type": "fit-x", "contains": "padding"}, "config": charts._theme(), **out["vega"]}
    return {"title": out["title"], "vega_lite": vega, "mark": out["mark"], "total_cases": len(cases),
            "note": "; ".join(notes),
            "text": f"{len(cases)} distinct cases. {out['text']}" + (f" ({'; '.join(notes)})" if notes else "")}



def _named_apart(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Two decisions with one name get their citation, or the chart adds them up in one row."""
    count = Counter(r["case"] for r in rows)
    return [{**r, "case": f"{r['case']} ({r['citation']})"} if count[r["case"]] > 1 else r for r in rows]


def _case_rows(rows: list[dict[str, Any]], d: Design) -> list[dict[str, Any]]:
    out = []
    for r in rows:
        out.append({"category": r["case"], "count": 1, "x": r[d.x], "y": r[d.y],
                    **({"group": r[d.color]} if d.color else {}), **({"size": r[d.size]} if d.size else {}),
                    **_behind([r])})
    return out


def _tips(d: Design) -> list[dict[str, Any]]:
    def tip(name: str, key: str) -> dict[str, Any]:
        fmt = {"format": ",d"} if name in ("word_count", "cited_count") else {}
        return {"field": key, "title": _label(name), **fmt}
    return ([{"field": "category", "title": "Case"}] + ([] if d.x == "case" else [tip(d.x, "x")]) + [tip(d.y, "y")]
            + ([tip(d.color, "group")] if d.color else []) + ([tip(d.size, "size")] if d.size else []))


def _size(d: Design) -> dict[str, Any]:
    return {"size": {"field": "size", "type": "quantitative", "title": _label(d.size).upper(),
                     "scale": {"range": [40, 520]}, "legend": {"symbolType": "circle", "format": ".1f" if d.size == "relevance" else ",d",
                                "tickCount": 3}}} if d.size else {}


def _case_text(rows: list[dict[str, Any]], d: Design) -> str:
    parts = [f"{r['case']} ({r['evidence_ids'][0]}): "
             + ", ".join(f"{_low(n)} {_num(n, r[n]) if _kind(n) == 'number' else r[n]}"
                         for n in (d.x, d.y, d.color, d.size) if n and n != "case") for r in rows[:TEXT_ROWS]]
    return "One mark per case. " + "; ".join(parts)


def _scatter(rows: list[dict[str, Any]], d: Design, color: dict[str, Any]) -> dict[str, Any]:
    mark: dict[str, Any] = {"type": "circle", "opacity": 0.85, "stroke": charts.PAPER, "strokeWidth": 1.5,
                            **({} if d.size else {"size": 140}), **({} if d.color else {"color": charts.BAR})}
    layer: dict[str, Any] = {"mark": mark}
    if d.mark == "line":
        layer = {"mark": {"type": "line", "point": {"size": 60}, "strokeWidth": 2,
                          **({} if d.color else {"color": charts.BAR})}}
    return {"mark": "line" if d.mark == "line" else "point",
            "title": f"{_label(d.y)} by {_low(d.x)}", "text": _case_text(rows, d),
            "vega": {**layer, "height": 320, "data": {"values": _case_rows(rows, d)},
                     "encoding": {"x": {"field": "x", **_axis_number(d.x)}, "y": {"field": "y", **_axis_number(d.y)},
                                  **color, **_size(d), "tooltip": _tips(d)}}}


def _strip(rows: list[dict[str, Any]], d: Design, color: dict[str, Any]) -> dict[str, Any]:
    """One mark per case along a number, a row per category (or per case)."""
    if d.x == "case":
        rows = sorted(rows, key=lambda r: -r[d.y])
        order = [r["case"] for r in rows]
    else:
        order = _levels(rows, d.x, MAX_CATEGORIES)
    bars = d.x == "case" and d.mark in ("auto", "bar") and d.y != "year"
    kind = {"type": "bar", "cornerRadiusEnd": 2} if bars else (
        {"type": "tick", "thickness": 2.5, "size": 18} if d.mark == "tick"
        else {"type": "circle", "opacity": 0.75, "stroke": charts.PAPER, "strokeWidth": 1, **({} if d.size else {"size": 130})})
    return {"mark": "bar" if bars else ("tick" if d.mark == "tick" else "point"),
            "title": f"{_label(d.y)} of each case" if d.x == "case" else f"{_label(d.y)} by {_low(d.x)}",
            "text": _case_text(rows, d),
            "vega": {"mark": {**kind, **({} if d.color else {"color": charts.BAR})},
                     "height": {"step": 30}, "data": {"values": _case_rows(rows, d)},
                     "encoding": {"y": {"field": "x", "type": "nominal", "title": None, "sort": order,
                                        "axis": {"labelLimit": 260}},
                                  "x": {"field": "y", **_axis_number(d.y)}, **color, **_size(d), "tooltip": _tips(d)}}}


def _summary(rows: list[dict[str, Any]], d: Design, colors: list[str], color: dict[str, Any]) -> dict[str, Any]:
    """A statistic of a number per category, with how many cases it rests on."""
    stat = d.stat or "median"
    fn = {"median": statistics.median, "mean": statistics.fmean, "min": min, "max": max}[stat]
    order = _levels(rows, d.x, MAX_CATEGORIES)
    rows = [r for r in rows if r[d.x] in order]
    data = []
    for key, members in _group(rows, [d.x, *([d.color] if d.color else [])]).items():
        v = float(fn([m[d.y] for m in members]))
        n = len({m["citation"] for m in members})
        data.append({"category": key[0], **({"group": key[1]} if d.color else {}), "value": round(v, 3), "count": n,
                     "label": f"{_num(d.y, v)}  ({n} case{'s' if n != 1 else ''})", **_behind(members)})
    data.sort(key=lambda r: (order.index(r["category"]), colors.index(r["group"]) if d.color else 0))
    tip = [{"field": "category", "title": _label(d.x)}] + ([{"field": "group", "title": _label(d.color)}] if d.color else []) \
        + [{"field": "value", "title": f"{stat.capitalize()} {_low(d.y)}", "format": {"year": "d", "relevance": ".2f"}.get(d.y, ",.0f")},
           {"field": "count", "title": "Cases"}]
    point = d.y == "year"
    enc_x = {"field": "value", "type": "quantitative", "title": None, "axis": None,
             "scale": {"zero": not point, "padding": 30} if point
             else {"domain": [0, 1.35 * max(r["value"] for r in data) or 1]}}
    offset = {"yOffset": {"field": "group", "sort": colors}} if d.color else {}
    return {"mark": "point" if point else "bar", "title": f"{stat.capitalize()} {_low(d.y)} by {_low(d.x)}",
            "text": "; ".join(f"{r['category']}{' / ' + r['group'] if d.color else ''}: {stat} {r['label']}"
                              for r in data[:TEXT_ROWS]),
            "vega": {"height": {"step": 18 if d.color else 30}, "data": {"values": data},
                     "encoding": {"y": {"field": "category", "type": "nominal", "title": None, "sort": order,
                                        "axis": {"labelLimit": 260}}, "x": enc_x, **offset, "tooltip": tip},
                     "layer": [{"mark": ({"type": "circle", "size": 140} if point else {"type": "bar", "cornerRadiusEnd": 2})
                                | ({} if d.color else {"color": charts.BAR}), "encoding": {**color}},
                               {"mark": {"type": "text", "align": "left", "dx": 10 if point else 6, "fontSize": 12,
                                         "color": charts.INK}, "encoding": {"text": {"field": "label"}}}]}}


def _counts(rows: list[dict[str, Any]], d: Design, colors: list[str], color: dict[str, Any]) -> dict[str, Any]:
    """Number of cases per category, or per range of a number."""
    if _kind(d.x) == "number":
        bins = _bins([r[d.x] for r in rows], d.x)
        rows = [{**r, "_x": next(lab for lo, hi, lab in bins if lo <= r[d.x] < hi)} for r in rows]
        order, key_x, title = [b[2] for b in bins], "_x", f"Cases by {_low(d.x)}"
    else:
        order, key_x, title = _levels(rows, d.x, 20), d.x, f"Cases by {_low(d.x)}"
        rows = [r for r in rows if r[d.x] in order]
    data = []
    for key, members in _group(rows, [key_x, *([d.color] if d.color else [])]).items():
        data.append({"category": key[0], **({"group": key[1], "group_order": colors.index(key[1])} if d.color else {}),
                     "count": len({m["citation"] for m in members}), **_behind(members)})
    data.sort(key=lambda r: (order.index(r["category"]), r.get("group_order", 0)))
    tip = [{"field": "category", "title": _label(d.x)}] + ([{"field": "group", "title": _label(d.color)}] if d.color else []) \
        + [{"field": "count", "title": "Cases"}]
    x = {"field": "count", "type": "quantitative", "axis": None, "stack": "zero"}
    top = max(sum(r["count"] for r in data if r["category"] == c) for c in order if any(r["category"] == c for r in data))
    text_on = {"field": "group", "type": "nominal", "legend": None,
               "scale": {"domain": colors, "range": charts._text_on(colors)}}
    layer: list[dict[str, Any]] = [{"mark": {"type": "bar", **({"stroke": charts.PAPER, "strokeWidth": 2} if d.color else
                                                               {"color": charts.BAR, "cornerRadiusEnd": 2})},
                                    "encoding": {**color, **({"order": {"field": "group_order"}} if d.color else {})}}]
    if d.color:
        layer.append({"mark": {"type": "text", "dx": -5, "align": "right", "fontSize": 11},
                      "encoding": {"order": {"field": "group_order"}, "color": text_on,
                                   "text": {"condition": {"test": f"datum.count >= {top * 0.08}", "field": "count"},
                                            "value": ""}}})
    else:
        layer.append({"mark": {"type": "text", "dx": 6, "align": "left", "fontSize": 12, "color": charts.INK},
                      "encoding": {"text": {"field": "count"}}})
    return {"mark": "bar", "title": title + (f", split by {_low(d.color)}" if d.color else ""),
            "text": "; ".join(f"{r['category']}{' / ' + r['group'] if d.color else ''}: {r['count']}" for r in data[:TEXT_ROWS]),
            "vega": {"height": {"step": 30}, "data": {"values": data},
                     "encoding": {"y": {"field": "category", "type": "nominal", "title": None, "sort": order,
                                        "scale": {"domain": order}, "axis": {"labelLimit": 300}},
                                  "x": x, "tooltip": tip},
                     "layer": layer, **({"resolve": {"scale": {"color": "independent"}}} if d.color else {})}}


def _heatmap(rows: list[dict[str, Any]], d: Design) -> dict[str, Any]:
    """Two category fields: the number of cases in each pair."""
    if d.color or d.size:
        raise DesignError("with a category on both x and y the cell shade is the number of cases; drop color and size")
    if "case" in (d.x, d.y):
        raise DesignError("case can only be paired with a number field")
    ys = _levels(rows, d.y, MAX_CATEGORIES)
    xs = _levels(rows, d.x, MAX_CATEGORIES)
    x, y = (d.x, d.y) if len(xs) <= len(ys) and _kind(d.x) != "list" else (d.y, d.x)
    xs, ys = (xs, ys) if x == d.x else (ys, xs)
    data = [{"group": k[0], "category": k[1], "count": len({m["citation"] for m in members}), **_behind(members)}
            for k, members in _group(rows, [x, y]).items()]
    top = max(r["count"] for r in data)
    tight = {"paddingInner": 0.06, "paddingOuter": 0}
    return {"mark": "heatmap", "title": f"Cases by {_low(y)} and {_low(x)}",
            "text": "; ".join(f"{r['category']} / {r['group']}: {r['count']}"
                              for r in sorted(data, key=lambda r: -r["count"])[:TEXT_ROWS]),
            "vega": {"height": {"step": 30}, "data": {"values": data},
                     "encoding": {"x": {"field": "group", "type": "nominal", "title": _label(x).upper(), "sort": xs,
                                        "scale": tight, "axis": {"orient": "top", "labelAngle": 0, "labelLimit": 130}},
                                  "y": {"field": "category", "type": "nominal", "title": _label(y).upper(), "sort": ys,
                                        "scale": tight, "axis": {"labelLimit": 280, "titleAngle": 0, "titleAlign": "left",
                                                                 "titleAnchor": "start", "titleY": -8, "titleX": -120}},
                                  "tooltip": [{"field": "category", "title": _label(y)},
                                              {"field": "group", "title": _label(x)}, {"field": "count", "title": "Cases"}]},
                     "layer": [{"mark": {"type": "rect", "stroke": charts.PAPER, "strokeWidth": 2},
                                "encoding": {"color": {"field": "count", "type": "quantitative", "legend": None,
                                                       "scale": {"range": ["#DCE3FA", "#2F4FD8"], "domainMin": 0}}}},
                               {"mark": {"type": "text", "fontSize": 13},
                                "encoding": {"text": {"field": "count"},
                                             "color": {"condition": {"test": f"datum.count > {0.55 * top}",
                                                                     "value": "#FFFFFF"}, "value": charts.INK}}}]}}
