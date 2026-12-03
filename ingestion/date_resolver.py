"""Rule-based date resolution: turn a spoken time phrase plus the LoCoMo session date into an absolute date.

The model extracts the time phrase (date_wording); this code computes date_resolved, at the coarsest
precision the words support (never more precise than the words give). Output formats match event_probe.py:
    YYYY-MM-DD   one day            ("yesterday", "last Friday")
    A/B          a range of days    ("last week" = Monday-Sunday of the previous week)
    YYYY-MM      a month            ("next month")
    YYYY         a year             ("five years ago")
Vague phrases ("recently", "as a kid") return None, and the caller keeps the model's value.

Conventions (rebuilt Oct 2026; the original file was lost, so these may differ from it):
- "last <weekday>" is the most recent such day strictly before the session day (same weekday -> 7 days ago).
- "last weekend" / "this past weekend" is the most recent Saturday-Sunday that ended before the session day.
- "a few weeks ago" is the range 28 to 14 days before the session day.

--rescore gives each event an event_id "{conv}_s{session}_e{position}" (e.g. conv-26_s2_e3). IDs are position-based:
re-running extraction (event_probe.py --all) changes them.

    python ingestion/date_resolver.py            # self-test
    python ingestion/date_resolver.py --rescore  # conv-26_events.json -> conv-26_events_resolved.json
"""
import argparse
import json
import re
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional, Union

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "ingestion" / "out"

WEEKDAYS = {"mon": 0, "tue": 1, "wed": 2, "thu": 3, "fri": 4, "sat": 5, "sun": 6}
WEEKDAY_RE = r"(mon(?:day)?|tue(?:s|sday)?|wed(?:nesday)?|thu(?:r|rs|rsday)?|fri(?:day)?|sat(?:urday)?|sun(?:day)?)\.?"
NUMBERS = {
    "a": 1, "an": 1, "one": 1, "a couple of": 2, "a couple": 2, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20,
}
NUM_RE = r"(\d+|a couple of|a couple|an|a|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty)"


def session_day(when: Union[str, date, datetime]) -> date:
    """'1:56 pm on 8 May, 2023' (LoCoMo session_N_date_time) -> date(2023, 5, 8)."""
    if isinstance(when, datetime):
        return when.date()
    if isinstance(when, date):
        return when
    return datetime.strptime(when.strip(), "%I:%M %p on %d %B, %Y").date()


def _day(d: date) -> str:
    return d.isoformat()


def _span(a: date, b: date) -> str:
    return f"{a.isoformat()}/{b.isoformat()}"


def _month(d: date, offset: int) -> str:
    y, m = divmod(d.year * 12 + d.month - 1 + offset, 12)
    return f"{y:04d}-{m + 1:02d}"


def _num(text: str) -> int:
    return int(text) if text.isdigit() else NUMBERS[text]


def _last_weekend(day: date) -> tuple[date, date]:
    """Most recent Saturday-Sunday that ended before `day`."""
    sunday = day - timedelta(days=(day.weekday() + 1) % 7 or 7)
    return sunday - timedelta(days=1), sunday


def resolve(wording: Optional[str], when: Union[str, date, datetime]) -> Optional[str]:
    """Time phrase + session date -> date string in one of the formats above, or None if no rule applies."""
    if not wording:
        return None
    w = " ".join(wording.lower().replace("’", "'").split())
    day = session_day(when)

    # Single days
    if re.search(r"\b(today|tonight|this morning|this afternoon|this evening|earlier today)\b", w):
        return _day(day)
    if re.search(r"\b(yesterday|last night)\b", w):
        return _day(day - timedelta(days=1))
    if re.search(r"\btomorrow\b", w):
        return _day(day + timedelta(days=1))
    if m := re.search(rf"\b{NUM_RE} days? ago\b", w):
        return _day(day - timedelta(days=_num(m.group(1))))
    if m := re.search(rf"\b(last|this past|past) {WEEKDAY_RE}(?!\w)", w):
        back = (day.weekday() - WEEKDAYS[m.group(2)[:3]]) % 7 or 7
        return _day(day - timedelta(days=back))
    if m := re.search(rf"\bnext {WEEKDAY_RE}(?!\w)", w):
        ahead = (WEEKDAYS[m.group(1)[:3]] - day.weekday()) % 7 or 7
        return _day(day + timedelta(days=ahead))

    # Weekends (checked before weeks so "weekend" never matches "week")
    if re.search(r"\b(last|this past|past) weekend\b", w):
        return _span(*_last_weekend(day))
    if m := re.search(rf"\b{NUM_RE} weekends? ago\b", w):
        sat, sun = _last_weekend(day)
        back = timedelta(weeks=_num(m.group(1)) - 1)
        return _span(sat - back, sun - back)
    if m := re.search(r"\b(this|next) weekend\b", w):
        # coming Saturday, or the current weekend if said on a Saturday/Sunday
        sat = day - timedelta(days=1) if day.weekday() == 6 else day + timedelta(days=5 - day.weekday())
        if m.group(1) == "next" and day.weekday() >= 5:
            sat += timedelta(weeks=1)
        return _span(sat, sat + timedelta(days=1))

    # Weeks (Monday-Sunday)
    monday = day - timedelta(days=day.weekday())
    if re.search(r"\blast week\b", w):
        return _span(monday - timedelta(weeks=1), monday - timedelta(days=1))
    if re.search(r"\bnext week\b", w):
        return _span(monday + timedelta(weeks=1), monday + timedelta(days=13))
    if re.search(r"\bthis week\b", w):
        return _span(monday, monday + timedelta(days=6))
    if re.search(r"\b(a few|few|several) weeks ago\b", w):
        return _span(day - timedelta(days=28), day - timedelta(days=14))
    if m := re.search(rf"\b{NUM_RE} weeks? ago\b", w):
        start = monday - timedelta(weeks=_num(m.group(1)))
        return _span(start, start + timedelta(days=6))

    # Months
    if re.search(r"\blast month\b", w):
        return _month(day, -1)
    if re.search(r"\bnext month\b", w):
        return _month(day, 1)
    if re.search(r"\bthis month\b", w):
        return _month(day, 0)
    if m := re.search(rf"\b{NUM_RE} months? ago\b", w):
        return _month(day, -_num(m.group(1)))

    # Years
    if re.search(r"\blast year\b", w):
        return str(day.year - 1)
    if re.search(r"\bnext year\b", w):
        return str(day.year + 1)
    if re.search(r"\bthis year\b", w):
        return str(day.year)
    if m := re.search(rf"\b{NUM_RE} years? ago\b", w):
        return str(day.year - _num(m.group(1)))

    return None  # vague: "recently", "when I was young", "since 17", "once or twice a year", ...


SELF_TEST = [
    # (wording, session date, expected)
    ("yesterday", "1:56 pm on 8 May, 2023", "2023-05-07"),
    ("last night", "2:24 pm on 14 August, 2023", "2023-08-13"),
    ("two days ago", "4:33 pm on 12 July, 2023", "2023-07-10"),
    ("today", "9:55 am on 22 October, 2023", "2023-10-22"),
    ("last Saturday", "1:14 pm on 25 May, 2023", "2023-05-20"),             # Thursday session
    ("last Friday", "10:37 am on 27 June, 2023", "2023-06-23"),
    ("last Friday", "1:51 pm on 15 July, 2023", "2023-07-14"),              # Saturday session: the day before
    ("last Fri", "10:31 am on 13 October, 2023", "2023-10-06"),             # abbreviation
    ("last Tues", "8:56 pm on 20 July, 2023", "2023-07-18"),
    ("last Friday", "8:00 pm on 20 October, 2023", "2023-10-13"),           # Friday session: 7 days ago
    ("next Monday", "1:14 pm on 25 May, 2023", "2023-05-29"),
    ("last week", "7:55 pm on 9 June, 2023", "2023-05-29/2023-06-04"),
    ("last week", "10:37 am on 27 June, 2023", "2023-06-19/2023-06-25"),
    ("last weekend", "1:51 pm on 15 July, 2023", "2023-07-08/2023-07-09"),  # Saturday session: previous weekend
    ("last weekend", "12:09 am on 13 September, 2023", "2023-09-09/2023-09-10"),
    ("this past weekend", "6:55 pm on 20 October, 2023", "2023-10-14/2023-10-15"),
    ("two weekends ago", "2:31 pm on 17 July, 2023", "2023-07-08/2023-07-09"),  # Monday session
    ("a few weeks ago", "1:51 pm on 15 July, 2023", "2023-06-17/2023-07-01"),
    ("next month", "1:14 pm on 25 May, 2023", "2023-06"),
    ("last month", "10:31 am on 13 October, 2023", "2023-09"),
    ("next month", "3:00 pm on 5 December, 2023", "2024-01"),               # year rollover
    ("last year", "1:56 pm on 8 May, 2023", "2022"),
    ("5 years ago", "7:55 pm on 9 June, 2023", "2018"),
    ("ten years ago", "10:37 am on 27 June, 2023", "2013"),
    ("recently", "8:56 pm on 20 July, 2023", None),
    ("when I was young", "10:37 am on 27 June, 2023", None),
    ("usually only once or twice a year", "8:56 pm on 20 July, 2023", None),
]


def self_test() -> bool:
    """Run resolve() on every SELF_TEST case, print each result, and return True if all pass."""
    failures = 0
    for wording, when, expected in SELF_TEST:
        got = resolve(wording, when)
        ok = got == expected
        failures += not ok
        print(f"  {'ok  ' if ok else 'FAIL'} {wording!r:38} @ {session_day(when)} -> {got}"
              + ("" if ok else f"   (expected {expected})"))
    print(f"\n{len(SELF_TEST) - failures}/{len(SELF_TEST)} passed")
    return failures == 0


def rescore(conv_id: str) -> None:
    """Re-apply the rules to saved events (no model calls). Keeps the model's date when no rule matches,
    and stores it as date_model next to date_resolved so the two can be compared."""
    src = OUT_DIR / f"{conv_id}_events.json"
    dst = OUT_DIR / f"{conv_id}_events_resolved.json"
    payload = json.loads(src.read_text(encoding="utf-8"))
    counts = {"rule": 0, "model": 0, "none": 0}
    changed = []
    for n, session in payload.items():
        session["events"] = [{"event_id": f"{conv_id}_s{n}_e{i}", **ev} for i, ev in enumerate(session["events"], 1)]
        for ev in session["events"]:
            model_value = ev.get("date_resolved")
            rule_value = resolve(ev.get("date_wording"), session["date"])
            ev["date_model"] = model_value
            ev["date_resolved"] = rule_value if rule_value is not None else model_value
            ev["date_source"] = "rule" if rule_value is not None else ("model" if model_value else "none")
            counts[ev["date_source"]] += 1
            if rule_value is not None and rule_value != model_value:
                changed.append((n, ev["name"], ev["date_wording"], model_value, rule_value))
    dst.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    total = sum(counts.values())
    ids = [ev["event_id"] for session in payload.values() for ev in session["events"]]
    print(f"{len(set(ids))}/{len(ids)} event IDs unique")
    print(f"{total} events: {counts['rule']} dated by rule, {counts['model']} kept the model's date, "
          f"{counts['none']} have no date")
    print(f"Rule changed the model's date on {len(changed)} events:")
    for n, name, wording, old, new in changed:
        print(f"  s{n:>2} {name[:45]:45} | {wording!r:20} | {old} -> {new}")
    print(f"\nSaved {dst}")


def main() -> None:
    """Command line: run the self-test (default) or --rescore one conversation's saved events."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--rescore", action="store_true", help="re-date saved events instead of running the self-test")
    ap.add_argument("--conv", default="conv-26")
    args = ap.parse_args()
    if args.rescore:
        rescore(args.conv)
    else:
        raise SystemExit(0 if self_test() else 1)


if __name__ == "__main__":
    main()
