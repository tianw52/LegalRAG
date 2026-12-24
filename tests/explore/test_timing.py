"""Chat step timing: estimates from earlier durations, and the step events."""

import json

from legalrag.explore.timing import MIN_SAMPLES, StepClock, StepTimes


def test_no_estimate_until_enough_samples():
    times = StepTimes(path=None)
    for _ in range(MIN_SAMPLES - 1):
        times.add("search_more", "m", 10.0)
    assert times.estimate("search_more", "m") is None
    times.add("search_more", "m", 10.0)
    assert times.estimate("search_more", "m")["median_s"] == 10.0


def test_estimate_is_per_kind_and_model_and_skips_failures():
    times = StepTimes(path=None)
    for d in (10, 20, 30):
        times.add("write", "a", d)
    times.add("write", "a", 500, ok=False)
    for d in (1, 1, 1):
        times.add("write", "b", d)
    assert times.estimate("write", "a")["median_s"] == 20.0
    assert times.estimate("write", "a")["n"] == 3
    assert times.estimate("write", "b")["median_s"] == 1.0
    assert times.estimate("verify", "a") is None


def test_range_covers_most_runs():
    times = StepTimes(path=None)
    for d in range(1, 51):
        times.add("k", "m", float(d))
    e = times.estimate("k", "m")
    assert e["low_s"] < e["median_s"] < e["high_s"]
    inside = sum(e["low_s"] <= d <= e["high_s"] for d in range(1, 51))
    assert inside >= 40


def test_only_recent_durations_count():
    times = StepTimes(path=None, keep=5)
    for _ in range(5):
        times.add("k", "m", 100.0)
    for _ in range(5):
        times.add("k", "m", 2.0)
    assert times.estimate("k", "m")["median_s"] == 2.0


def test_durations_survive_a_restart(tmp_path):
    path = tmp_path / "times.jsonl"
    first = StepTimes(path=path)
    for d in (4, 5, 6):
        first.add("verify", "m", d)
    assert len(path.read_text().splitlines()) == 3
    assert json.loads(path.read_text().splitlines()[0])["kind"] == "verify"
    assert StepTimes(path=path).estimate("verify", "m")["median_s"] == 5.0


def test_clock_sends_start_and_end_with_estimate():
    times = StepTimes(path=None)
    for d in (3, 3, 3):
        times.add("verify", "m", d)
    sent, record = [], []
    clock = StepClock(sent.append, model="m", times=times, record=record)
    step = clock.start("verify")
    assert sent[0]["event"] == "step_start" and sent[0]["estimate"]["median_s"] == 3.0
    assert sent[0]["message"] == "Checking the answer against the sources"
    clock.end(step)
    assert sent[1]["event"] == "step_end" and sent[1]["id"] == step and sent[1]["ok"] is True
    assert record[0]["kind"] == "verify" and times.estimate("verify", "m")["n"] == 4
    assert clock.end(step) is None


def test_clock_end_kind_closes_only_those_kinds():
    sent = []
    clock = StepClock(sent.append, times=StepTimes(path=None))
    clock.start("think")
    clock.start("search_more", "Searching again")
    clock.end_kind("think")
    assert clock.is_open("search_more") and not clock.is_open("think")
    clock.end_kind()
    assert not clock.is_open("search_more")


async def test_parallel_calls_of_one_tool_close_their_own_steps():
    import asyncio

    from legalrag.explore import chat_tools

    events = []
    clock = StepClock(events.append, model="m", times=StepTimes(path=None))
    deps = type("Deps", (), {"clock": clock, "log": []})()

    @chat_tools._timed("search_more")
    async def slow(deps, wait):
        chat_tools._status(deps, "search_more", f"wait {wait}")
        await asyncio.sleep(wait)
        return "ok"

    await asyncio.gather(slow(deps, 0.05), slow(deps, 0.25))
    ends = {e["id"]: e["duration_s"] for e in events if e["event"] == "step_end"}
    assert len(ends) == 2
    assert sorted(ends.values())[0] < 0.2 <= sorted(ends.values())[1]
