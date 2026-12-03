"""Score extracted event dates against LoCoMo's gold answers for temporal questions (category 2).

For each question, find the events that cite one of its gold evidence turns, turn the gold answer into a
date span, and check whether an event's date overlaps it. Overlap counts as right (lenient: an event dated
to a whole month or year is right if the gold day falls inside it; those are marked "coarse").

Each question gets one outcome:
    right    an event's date overlaps the gold span
    wrong    events were found and dated, but none overlaps
    no date  events were found, none has a date
    no event no event cites the gold turn (strict); --loose also accepts a same-session event
             whose name shares a content word with the question

Rebuilt Oct 2026 (the original scorer behind "28/37" was lost); how the gold phrases are read is below.

    python ingestion/date_scorer.py                 # scores date_model and date_resolved side by side
    python ingestion/date_scorer.py --loose -v      # looser event matching, per-question listing
"""
import argparse
import json
import re
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional

from date_resolver import WEEKDAYS, _last_weekend, session_day
from event_probe import resolved_span

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "flat_rag_baseline" / "data" / "locomo10.json"
OUT_DIR = ROOT / "ingestion" / "out"

MONTHS = "january|february|march|april|may|june|july|august|september|october|november|december"
STOPWORDS = set("""when did does do is was were the a an to of in on at for and with her his their go went
    how long has have had ago what caroline melanie s during together""".split())


def _parse_day(text: str) -> date:
    return datetime.strptime(text.strip(), "%d %B %Y").date()


def gold_span(answer: str, said_on: date) -> Optional[tuple[date, date]]:
    """LoCoMo gold answer -> (start, end). `said_on` is the evidence session's date, used for answers
    without an anchor ("10 years ago", "4 years", "13 August")."""
    a = " ".join(str(answer).lower().split())
    anchor = re.search(rf"(\d{{1,2}} (?:{MONTHS}) \d{{4}})$", a)
    if anchor and a != anchor.group(1):
        d = _parse_day(anchor.group(1))
        if m := re.match(r"the (mon|tue|wed|thu|fri|sat|sun)[a-z]* before", a):
            back = (d.weekday() - WEEKDAYS[m.group(1)]) % 7 or 7
            return d - timedelta(days=back), d - timedelta(days=back)
        if a.startswith("the week before"):     # the 7 days before the anchor
            return d - timedelta(days=7), d - timedelta(days=1)
        if a.startswith("the week of"):         # Monday-Sunday week containing the anchor
            monday = d - timedelta(days=d.weekday())
            return monday, monday + timedelta(days=6)
        if a.startswith("the weekend before"):
            return _last_weekend(d)
        if m := re.match(r"(\w+) weekends before", a):
            n = {"two": 2, "three": 3}.get(m.group(1)) or int(m.group(1))
            sat, sun = _last_weekend(d)
            return sat - timedelta(weeks=n - 1), sun - timedelta(weeks=n - 1)
        return None
    if re.fullmatch(rf"\d{{1,2}} (?:{MONTHS}) \d{{4}}", a):
        d = _parse_day(a)
        return d, d
    if m := re.fullmatch(rf"(\d{{1,2}} (?:{MONTHS}))", a):           # "13 August": year of the session
        d = _parse_day(f"{m.group(1)} {said_on.year}")
        return d, d
    if m := re.fullmatch(rf"({MONTHS}) (\d{{4}})", a):
        return resolved_span(datetime.strptime(a, "%B %Y").strftime("%Y-%m"))
    if m := re.fullmatch(r"(?:since |in )?(\d{4})", a):
        y = int(m.group(1))
        return date(y, 1, 1), date(y, 12, 31)
    if m := re.fullmatch(r"(\d+) years?(?: ago)?", a):               # durations: start year
        y = said_on.year - int(m.group(1))
        return date(y, 1, 1), date(y, 12, 31)
    return None


def content_words(text: str) -> set[str]:
    """Lowercase words longer than 2 letters that are not in STOPWORDS."""
    return {w for w in re.findall(r"[a-z]+", text.lower()) if w not in STOPWORDS and len(w) > 2}


def score(events_path: Path, conv_id: str, loose: bool, verbose: bool) -> None:
    """Score event dates against the conversation's temporal questions and print the tallies per date field."""
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    sample = next(c for c in data if c["sample_id"] == conv_id)
    sessions = json.loads(events_path.read_text(encoding="utf-8"))
    events = [(int(n), ev) for n, s in sessions.items() for ev in s["events"]]
    fields = ["date_model", "date_resolved"] if any("date_model" in ev for _, ev in events) else ["date_resolved"]

    questions = [q for q in sample["qa"] if q.get("category") == 2 and q.get("evidence")]
    tallies = {f: {"right": 0, "wrong": 0, "no date": 0, "no event": 0, "coarse": 0} for f in fields}
    unparsed = []
    for i, q in enumerate(questions, 1):
        turns = set(re.findall(r"D\d+:\d+", " ".join(q["evidence"])))
        session_n = int(min(turns, key=lambda t: int(t[1:].split(":")[0]))[1:].split(":")[0])
        said_on = session_day(sample["conversation"][f"session_{session_n}_date_time"])
        gold = gold_span(q["answer"], said_on)
        if gold is None:
            unparsed.append(q["answer"])

        matched = [ev for _, ev in events if turns & set(re.findall(r"D\d+:\d+", " ".join(ev["evidence"])))]
        how = "turn"
        if not matched and loose:
            words = content_words(q["question"])
            matched = [ev for n, ev in events if n == session_n and words & content_words(ev["name"])]
            how = "session+word"

        line = [f"{i:>2}. {q['question'][:62]:62} gold={q['answer']!s:34}"]
        for f in fields:
            dated = [(ev, resolved_span(ev.get(f))) for ev in matched]
            dated = [(ev, sp) for ev, sp in dated if sp]
            hits = [(ev, sp) for ev, sp in dated if gold and sp[0] <= gold[1] and gold[0] <= sp[1]]
            if not matched:
                outcome = "no event"
            elif not dated:
                outcome = "no date"
            elif hits:
                outcome = "right"
                gold_days = (gold[1] - gold[0]).days + 1
                if min((sp[1] - sp[0]).days + 1 for _, sp in hits) > max(gold_days, 31):
                    tallies[f]["coarse"] += 1
                    outcome = "right (coarse)"
            else:
                outcome = "wrong"
            tallies[f][outcome.split(" (")[0]] += 1
            shown = ", ".join(sorted({str(ev.get(f)) for ev in matched})) or "-"
            line.append(f"   {f:13} {outcome:15} {shown}")
        if verbose:
            via = f" (matched by {how}: {', '.join(ev['name'] for ev in matched)})" if matched else ""
            print(line[0] + via)
            print("\n".join(line[1:]))

    n = len(questions)
    print(f"\n{conv_id}: {n} temporal questions with evidence; events from {events_path.name}; "
          f"matching = {'turn, then session+word' if loose else 'evidence turn only'}")
    for f in fields:
        t = tallies[f]
        print(f"  {f:13}  right {t['right']}/{n} (of which coarse {t['coarse']})   wrong {t['wrong']}   "
              f"no date {t['no date']}   no event {t['no event']}")
    if unparsed:
        print(f"  gold answers not parsed (scored as wrong if an event is dated): {unparsed}")


def main() -> None:
    """Command line: parse arguments and run score()."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--conv", default="conv-26")
    ap.add_argument("--events", default=None, help="default: out/<conv>_events_resolved.json")
    ap.add_argument("--loose", action="store_true", help="fall back to same-session events sharing a word")
    ap.add_argument("-v", "--verbose", action="store_true", help="per-question listing")
    args = ap.parse_args()
    path = Path(args.events) if args.events else OUT_DIR / f"{args.conv}_events_resolved.json"
    score(path, args.conv, args.loose, args.verbose)


if __name__ == "__main__":
    main()
