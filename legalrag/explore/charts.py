"""Chat charts as Vega-Lite specs.  The model chooses what to count; code supplies every number
and picks a form that the numbers can carry.

The chat's ``make_chart`` action counts cases by one field (optionally split by a second) with
``stats.py``.  This module turns the counts into a Vega-Lite spec from a fixed template:

* ``bar``: one field, horizontal bars (years: columns), count printed at each bar;
* ``stacked_bar`` / ``grouped_bar``: two fields, with enough cases to compare;
* ``heatmap``: two fields with few cases, the count printed in each cell;
* ``share``: how one whole splits (≤ 6 parts), a single bar cut into parts;
* ``line``: one count over years, when some year has enough cases for a trend;
* ``timeline``: cases over years when there are few a year, one dot per case.

``choose_type`` turns the model's request into a type; ``fit_type`` changes it once the counts
are known (``too_few`` says when no chart should be drawn at all).  Colours are fixed per value
(court level, outcome, who won, province), so a value has the same colour in every chart, and
the theme follows the site (web/src/theme.css).

Data rows: ``category`` (value of the counted field), ``group`` (value of the split field, when
split), ``count`` (number of distinct cases), plus ``evidence_ids`` / ``citations`` so a click on
a mark opens its passages.  Timeline rows are one per case.
"""

from __future__ import annotations

from typing import Any

from legalrag.explore import stats

CHART_TYPES = ("bar", "stacked_bar", "grouped_bar", "heatmap", "share", "line", "timeline")
SPLIT_CHARTS = ("stacked_bar", "grouped_bar", "heatmap")
SINGLE_CHARTS = ("share",)
SCHEMA = "https://vega.github.io/schema/vega-lite/v6.json"

MIN_CASES = 3
LINE_MIN_COUNT = 5
YEAR_COLUMN_MIN = 4
SPLIT_MIN_CASES = 20
MAX_STACK_SERIES = 4
MAX_SHARE_PARTS = 6

INK, MUTED, FAINT, LINE, PAPER = "#111111", "#55554F", "#6E6E68", "#D9D8D2", "#F2F1ED"
BAR = "#33332F"
OTHER_GREY, UNKNOWN_GREY = "#77766F", "#CFCEC7"
FONT = "Archivo, system-ui, sans-serif"
MONO = "IBM Plex Mono, ui-monospace, monospace"
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00"]
VALUE_COLORS: dict[str, str] = {
    "Supreme Court": "#0072B2", "Appeal courts": "#56B4E9", "Superior courts": "#009E73",
    "Provincial courts": "#E69F00", "Tribunals": "#CC79A7",
    "Responsibility decided": "#0072B2", "Earlier decision reviewed": "#E69F00", "Sent back": "#009E73",
    "Penalty or remedy set": "#CC79A7", "Procedural ruling": "#56B4E9",
    "Side that brought the case": "#008C84", "Side that answered it": "#C27A1A", "Partly both": "#6B4FA0",
    "Federal": "#2F4FD8",
    stats.OTHER: OTHER_GREY, stats.UNKNOWN: UNKNOWN_GREY,
}
_PROVINCES = ["Ontario", "Quebec", "British Columbia", "Alberta", "Manitoba", "Saskatchewan", "Nova Scotia",
              "New Brunswick", "Newfoundland and Labrador", "Prince Edward Island", "Yukon",
              "Northwest Territories", "Nunavut"]
_PROVINCE_COLORS = ["#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00"]
VALUE_COLORS.update({p: _PROVINCE_COLORS[i % len(_PROVINCE_COLORS)] for i, p in enumerate(_PROVINCES)})


NATURAL_ORDER: dict[str, list[str]] = {
    "court_level": ["Supreme Court", "Appeal courts", "Superior courts", "Provincial courts", "Tribunals"],
    "succeeded": ["Side that brought the case", "Side that answered it", "Partly both"],
}


_LIGHT = {"#008C84", "#C27A1A", UNKNOWN_GREY, "#56B4E9", "#E69F00"}


class ChartError(ValueError):
    """The chart cannot be built as asked; the message says why (it goes back to the model)."""


def colors_for(labels: list[str]) -> list[str]:
    """A colour per label: the value's fixed colour, else the palette in order (never by rank).

    The provinces share five colours; the second of two that meet in one chart takes a free one."""
    out: list[str] = []
    taken = {VALUE_COLORS.get(lab) for lab in labels}
    for lab in labels:
        color = VALUE_COLORS.get(lab)
        if color is None or color in out:
            color = next((c for c in PALETTE if c not in taken), PALETTE[len(out) % len(PALETTE)])
            taken.add(color)
        out.append(color)
    return out


def _natural(labels: list[str], field: str | None) -> list[str]:
    order = NATURAL_ORDER.get(field or "")
    if not order:
        return labels
    rank = {lab: i for i, lab in enumerate([*order, stats.OTHER, stats.UNKNOWN])}
    return sorted(labels, key=lambda lab: rank.get(lab, len(rank)))


def categories(result: dict[str, Any]) -> list[str]:
    """Category labels in drawing order: natural order where there is one, else largest first."""
    return _natural([b["label"] for b in result["bars"]], result["field"])


def series_of(result: dict[str, Any]) -> list[str]:
    """Split labels in drawing order (legend, stacks, rows)."""
    return _natural(list(result.get("series") or []), result.get("by"))


def _text_on(labels: list[str]) -> list[str]:
    """Text colour for a number printed on each label's fill: ink on light fills, white on dark."""
    return [INK if f in _LIGHT else "#FFFFFF" for f in colors_for(labels)]


def title_for(result: dict[str, Any]) -> str:
    """The chart title, built from the fields so it never guesses (e.g. which party won)."""
    title = f"{result.get('noun', 'case').capitalize()}s by {result['label'].lower()}"
    return title + (f", split by {result['by_label'].lower()}" if result.get("by") else "")


def rows(result: dict[str, Any]) -> list[dict[str, Any]]:
    """Data rows for the chart from a ``stats.case_counts`` / ``cross_counts`` result."""
    out: list[dict[str, Any]] = []
    for b in result["bars"]:
        if result.get("by"):
            for sg in b["segments"]:
                out.append({"category": b["label"], "group": sg["label"], "count": sg["count"],
                            "evidence_ids": sg["evidence_ids"], "citations": sg["citations"]})
        else:
            out.append({"category": b["label"], "count": b["count"], "evidence_ids": b["evidence_ids"],
                        "citations": b["citations"]})
    return out


def case_rows(result: dict[str, Any]) -> list[dict[str, Any]]:
    """Timeline rows: one per case with a known year (stacked by ``pos``), or with a split one per
    year and group (``count`` cases)."""
    out: list[dict[str, Any]] = []
    for b in result["bars"]:
        if not str(b["label"]).isdigit():
            continue
        if result.get("by"):
            for sg in b["segments"]:
                out.append({"category": b["label"], "year": int(b["label"]), "group": sg["label"],
                            "count": sg["count"], "citation": "; ".join(sg["citations"][:4]),
                            "evidence_ids": sg["evidence_ids"], "citations": sg["citations"]})
            continue
        ev_by_doc = b.get("_ev_by_doc") or {}
        for pos, (doc, cite) in enumerate(zip(b["doc_ids"], b["citations"])):
            out.append({"category": b["label"], "year": int(b["label"]), "citation": cite, "pos": pos,
                        "evidence_ids": ev_by_doc.get(doc, []), "citations": [cite], "count": 1})
    return out


def choose_type(chart: str | None, field: str, split_by: str | None) -> str:
    """The chart type for the request, before the counts are known."""
    if chart == "donut":
        chart = "share"
    if chart in (None, "", "auto"):
        if split_by:
            return "stacked_bar"
        return "share" if field == "succeeded" else "bar"
    if chart == "line" and split_by:
        return "stacked_bar"
    if chart not in CHART_TYPES:
        raise ChartError(f"unknown chart type {chart!r}; use one of: {', '.join(CHART_TYPES)}")
    if chart in SPLIT_CHARTS and not split_by:
        raise ChartError(f"a {chart} needs split_by (a second field); use bar for one field")
    if chart in SINGLE_CHARTS and split_by:
        raise ChartError(f"a {chart} shows one field only; drop split_by or use stacked_bar")
    if chart == "timeline" and field != "year":
        raise ChartError("a timeline is over decision years; use field year")
    return chart


def too_few(result: dict[str, Any]) -> str | None:
    """Why the counts are better said in words than drawn (None: draw)."""
    if result["total_cases"] < MIN_CASES:
        return f"only {result['total_cases']} case{'s' if result['total_cases'] != 1 else ''}"
    if len(result["bars"]) < 2 and not result.get("by"):
        return f"all {result['total_cases']} cases have the same {result['label'].lower()}"
    return None


def fit_type(chart: str, result: dict[str, Any]) -> str:
    """The type actually drawn once the counts are known.

    Few cases make some forms unreadable: columns of 1s over years, stacks with many colours,
    a line of 0s and 1s.  These become a timeline (one dot per case) or a heatmap (the counts
    written in the cells).
    """
    split = bool(result.get("by"))
    if result["field"] == "year" and chart in ("bar", "stacked_bar", "grouped_bar", "line", "timeline"):
        if chart == "timeline" or _max_total(result) < YEAR_COLUMN_MIN:
            return "timeline"
        if chart == "line" and _max_total(result) < LINE_MIN_COUNT:
            return "stacked_bar" if split else "bar"
        return chart
    if split and chart in ("stacked_bar", "grouped_bar"):
        if result["total_cases"] < SPLIT_MIN_CASES or len(result.get("series") or []) > MAX_STACK_SERIES:
            return "heatmap"
    if chart == "share" and len(result["bars"]) > MAX_SHARE_PARTS:
        return "bar"
    return chart


def _max_total(result: dict[str, Any]) -> int:
    return max((b["count"] for b in result["bars"]), default=0)


def _max_cell(result: dict[str, Any]) -> int:
    if result.get("by"):
        return max((sg["count"] for b in result["bars"] for sg in b["segments"]), default=1)
    return _max_total(result)


def _fill_years(data: list[dict[str, Any]], has_group: bool, series: list[str]) -> list[dict[str, Any]]:
    """Columns over years: years with no case get a 0, so the time axis has no jumps."""
    years = sorted(int(r["category"]) for r in data if str(r["category"]).isdigit())
    if not years:
        return data
    have = {(r["category"], r.get("group")) for r in data}
    out = list(data)
    for y in range(years[0], years[-1] + 1):
        for g in (series if has_group else [None]):
            if (str(y), g) not in have:
                out.append({"category": str(y), **({"group": g} if g is not None else {}), "count": 0,
                            "evidence_ids": [], "citations": []})
    return sorted(out, key=lambda r: (r["category"], r.get("group") or ""))


def _count_ticks(top: int) -> list[int]:
    """Whole-number ticks (a case count is never 0.5)."""
    step = max(1, -(-top // 6))
    return list(range(0, top + step, step))


def template(chart: str, result: dict[str, Any]) -> dict[str, Any]:
    """The fixed Vega-Lite drawing part (no data) for a chart type."""
    cat_title = result["label"]
    grp_title = result.get("by_label") or ""
    series = series_of(result)
    years = result["field"] == "year"
    tip = [{"field": "category", "title": cat_title}] + ([{"field": "group", "title": grp_title}] if series else []) \
        + [{"field": "count", "title": "Cases"}]
    hidden = {"field": "count", "type": "quantitative", "axis": None}
    cat = {"field": "category", "type": "ordinal" if years else "nominal", "title": None,
           "sort": "ascending" if years else categories(result),
           "axis": {"labelLimit": 260, "labelAngle": 0, "labelOverlap": "parity"} if years else {"labelLimit": 260}}
    grp_color = {"field": "group", "type": "nominal", "title": grp_title.upper(), "sort": series,
                 "scale": {"domain": series, "range": colors_for(series)}}
    along, size = ("x", "y") if years else ("y", "x")
    end_label = {"type": "text", "fontSize": 12, "color": INK,
                 **({"dy": -8, "baseline": "bottom"} if years else {"dx": 6, "align": "left", "baseline": "middle"})}

    if chart == "bar":
        return {"encoding": {along: cat, size: hidden, "tooltip": tip},
                "layer": [{"mark": {"type": "bar", "color": BAR, "cornerRadiusEnd": 2}},
                          {"mark": end_label,
                           "encoding": {"text": {"condition": {"test": "datum.count > 0", "field": "count"},
                                                 "value": ""}}}]}
    if chart == "stacked_bar":
        top = _max_total(result)
        seg = {**hidden, "stack": "zero"}
        return {"encoding": {along: cat, "tooltip": tip},
                "layer": [{"mark": {"type": "bar", "stroke": PAPER, "strokeWidth": 2},
                           "encoding": {size: seg, "color": grp_color, "order": {"field": "group_order"}}},
                          {"mark": {"type": "text", "fontSize": 11,
                                    **({"dy": 10, "baseline": "top"} if years
                                       else {"dx": -5, "align": "right", "baseline": "middle"})},
                           "encoding": {size: seg, "order": {"field": "group_order"},
                                        "color": {"field": "group", "type": "nominal", "legend": None,
                                                  "scale": {"domain": series, "range": _text_on(series)}},
                                        "text": {"condition": {"test": f"datum.count >= {max(1, top) * 0.12}",
                                                               "field": "count"}, "value": ""}}},
                          {"transform": [{"aggregate": [{"op": "sum", "field": "count", "as": "total"}],
                                          "groupby": ["category"]}],
                           "mark": end_label,
                           "encoding": {size: {"field": "total", "type": "quantitative", "axis": None},
                                        "text": {"condition": {"test": "datum.total > 0", "field": "total"},
                                                 "value": ""}}}],
                "resolve": {"scale": {"color": "independent"}}}
    if chart == "grouped_bar":
        return {"encoding": {"x": {**cat, "axis": {"labelAngle": 0, "labelLimit": 160}}, "y": hidden,
                             "xOffset": {"field": "group", "sort": series}, "tooltip": tip},
                "layer": [{"mark": {"type": "bar", "cornerRadiusEnd": 2}, "encoding": {"color": grp_color}},
                          {"mark": {"type": "text", "dy": -8, "baseline": "bottom", "fontSize": 11, "color": INK},
                           "encoding": {"text": {"field": "count", "type": "quantitative"}}}]}
    if chart == "heatmap":
        top = max(1, _max_cell(result))
        tight = {"paddingInner": 0.06, "paddingOuter": 0}
        x = {"field": "group", "type": "nominal", "title": grp_title.upper(), "sort": series, "scale": tight,
             "axis": {"labelAngle": 0, "labelLimit": 130, "orient": "top", "labelPadding": 4}}
        y = {**cat, "scale": tight, "axis": {"labelLimit": 260, **({"labelAngle": 0} if years else {})}}
        return {"encoding": {"x": x, "y": y, "tooltip": tip},
                "layer": [{"mark": {"type": "rect", "stroke": PAPER, "strokeWidth": 2},
                           "encoding": {"color": {"field": "count", "type": "quantitative", "legend": None,
                                                  "scale": {"range": ["#DCE3FA", "#2F4FD8"], "domainMin": 0}}}},
                          {"mark": {"type": "text", "fontSize": 13},
                           "encoding": {"text": {"field": "count", "type": "quantitative"},
                                        "color": {"condition": {"test": f"datum.count > 0.55 * {top}",
                                                                "value": "#FFFFFF"}, "value": INK}}}]}
    if chart == "share":
        labels = categories(result)
        part = {"field": "count", "type": "quantitative", "stack": "zero", "axis": None,
                "scale": {"domain": [0, max(1, result["total_cases"])], "nice": False}}
        fills = colors_for(labels)
        return {"encoding": {"x": part, "order": {"field": "order"}, "tooltip": tip},
                "layer": [{"mark": {"type": "bar", "stroke": PAPER, "strokeWidth": 2, "height": 44},
                           "encoding": {"color": {"field": "category", "type": "nominal", "title": None,
                                                  "sort": labels,
                                                  "scale": {"domain": labels, "range": fills}}}},
                          {"mark": {"type": "text", "dx": -8, "align": "right", "baseline": "middle",
                                    "fontSize": 14, "fontWeight": "bold"},
                           "encoding": {"text": {"field": "count", "type": "quantitative"},
                                        "color": {"field": "category", "type": "nominal", "legend": None,
                                                  "scale": {"domain": labels, "range": _text_on(labels)}}}}],
                "resolve": {"scale": {"color": "independent"}}}
    if chart == "line":
        top = _max_total(result)
        return {"mark": {"type": "line", "color": BAR, "strokeWidth": 2, "point": {"size": 50, "color": BAR}},
                "encoding": {"x": {**cat, "type": "ordinal"},
                             "y": {"field": "count", "type": "quantitative", "title": None,
                                   "axis": {"values": _count_ticks(top), "format": "d", "grid": True}},
                             "tooltip": tip}}
    if chart == "timeline":
        years_known = [int(b["label"]) for b in result["bars"] if str(b["label"]).isdigit()] or [0]
        x = {"field": "year", "type": "quantitative", "title": None,
             "scale": {"domain": [min(years_known) - 0.5, max(years_known) + 0.5], "zero": False, "nice": False},
             "axis": {"format": "d", "tickMinStep": 1, "grid": True, "labelOverlap": "parity"}}
        dot_tip = [{"field": "citation", "title": "Case"}, {"field": "category", "title": "Year"}] \
            + ([{"field": "group", "title": grp_title}] if series else [])
        if series:
            top = max(1, _max_cell(result))
            y = {"field": "group", "type": "nominal", "title": None, "sort": series, "axis": {"labelLimit": 220}}
            return {"encoding": {"x": x, "y": y, "tooltip": [*dot_tip, {"field": "count", "title": "Cases"}]},
                    "layer": [{"mark": {"type": "circle", "opacity": 1, "stroke": PAPER, "strokeWidth": 1.5},
                               "encoding": {"color": {**grp_color, "legend": None},
                                            "size": {"field": "count", "type": "quantitative", "legend": None,
                                                     "scale": {"domain": [1, max(2, top)], "range": [130, 420]}}}},
                              {"mark": {"type": "text", "fontSize": 11, "fontWeight": "bold", "color": "#FFFFFF"},
                               "encoding": {"text": {"condition": {"test": "datum.count > 1", "field": "count"},
                                                     "value": ""}}}]}
        return {"mark": {"type": "circle", "size": 150, "opacity": 1, "color": BAR},
                "encoding": {"x": x, "y": {"field": "pos", "type": "ordinal", "axis": None, "sort": "descending"},
                             "tooltip": dot_tip}}
    raise ChartError(f"unknown chart type {chart!r}")


def _theme() -> dict[str, Any]:
    """The site's look: paper shows through, Archivo text, mono small-caps titles, hairlines."""
    title = {"titleFont": MONO, "titleFontSize": 10, "titleColor": FAINT, "titleFontWeight": "normal"}
    return {"font": FONT, "view": {"stroke": None},
            "axis": {"domain": False, "ticks": False, "grid": False, "labelFontSize": 12, "labelColor": MUTED,
                     "labelPadding": 6, **title},
            "axisQuantitative": {"gridColor": LINE},
            "legend": {"labelFontSize": 12, "labelColor": MUTED, "orient": "top", "direction": "horizontal",
                       "columns": 3, "labelLimit": 240, "symbolType": "square", "symbolSize": 100,
                       "columnPadding": 14, **title},
            "text": {"font": FONT},
            "scale": {"bandPaddingInner": 0.35},
            "range": {"category": PALETTE}}


def build(result: dict[str, Any], chart: str, title: str | None = None) -> dict[str, Any]:
    """The full Vega-Lite spec: template + data + theme."""
    body = template(chart, result)
    has_group = bool(result.get("by"))
    series = series_of(result)
    if chart == "timeline":
        data = case_rows(result)
    else:
        data = rows(result)
        if result["field"] == "year" and chart in ("bar", "stacked_bar", "line"):
            data = _fill_years(data, has_group, series)
    if has_group:
        for r in data:
            r["group_order"] = series.index(r["group"]) if r["group"] in series else len(series)
    if chart == "share":
        labels = categories(result)
        for r in data:
            r["order"] = labels.index(r["category"])
    n_cat = len({r["category"] for r in data})
    years = result["field"] == "year"
    if chart == "timeline":
        height: Any = ({"step": 36} if has_group
                       else max(70, 26 * (max((r["pos"] for r in data), default=0) + 1) + 20))
    elif chart == "share":
        height = 60
    elif chart in ("bar", "stacked_bar", "heatmap") and not years:
        height = {"step": 30}
    else:
        height = 260 if n_cat > 1 else 160
    return {
        "$schema": SCHEMA,
        "title": title or title_for(result),
        **body,
        "data": {"values": data},
        "width": "container",
        "height": height,
        "background": None,
        "autosize": {"type": "fit-x", "contains": "padding"},
        "config": _theme(),
    }
