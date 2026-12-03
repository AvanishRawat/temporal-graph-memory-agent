"""Propose OutcomeOf pairs (plan -> outcome) between extracted events. Rules only: no embeddings, no model calls.

Edge direction: (plan:Event)-[:OutcomeOf]->(outcome:Event).

Rules
1. A candidate outcome is an occurred event in a LATER session that shares at least one person and at least one
   content word in its name (lowercased, stopwords removed, one common suffix stripped so adopting/adoption and
   child/children match). Words in GENERIC_WORDS (kids, trip, work, ...) count only alongside another shared word.
1b. Person names never count as shared words: both speakers, plus names in any event's people list ("Nate",
   "Melanie's kids" -> melanie; lowercase entries like "turtles" or "Harry Potter fan" are not names).
2. Dated plan (date_resolved not null): keep only candidates whose date span (or their session day, if undated)
   lies entirely inside the plan's span.
2b. If a plan's span ends BEFORE its own session day, the date is when the plan was made, not when it happens
   (D5:4 "I just signed up for a pottery class yesterday"), so the plan is handled as undated (rule 3).
3. Undated plan: star. The plan links directly to every later matching outcome, one edge each. Outcomes are never
   linked to each other.
3b. In the star, a candidate whose date span ends before the plan's own session day is skipped (it happened before
   the plan existed, e.g. "pottery creation" seven years ago). Undated candidates are kept.
4. Only the earliest plan on a topic is a star center. A planned event that matches (as in rule 1) a plan from an
   earlier session gets no edges and is flagged possible_duplicate_plan.
5. Statuses are never changed; a wrongly-marked event is simply skipped (e.g. s13_e1 is marked planned).
6. outcome_note = the outcome's name minus the words it shares with the plan (e.g. "council meeting"); if fewer than
   two content words are left, the full outcome name.

The `correct` column is copied from the hand-checked labels file when (plan_id, outcome_id) matches; new edges are
left blank for hand-checking.

    python ingestion/outcome_linker.py    # conv-26_events_corrected.json (else _resolved) -> conv-26_outcome_links.csv
                                          # labels from conv-26_outcome_links_checked.csv
"""
import argparse
import csv
import json
import re
from pathlib import Path

from date_resolver import session_day
from event_probe import DATA_PATH, resolved_span

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "ingestion" / "out"

COLUMNS = ["plan_id", "plan_name", "plan_session", "outcome_id", "outcome_name", "outcome_session", "outcome_date",
           "shared_people", "shared_words", "outcome_note", "flag", "correct"]


def stem(word: str) -> str:
    """Strip one common suffix so simple word forms match: adopting/adoption -> adopt, children -> child."""
    for suffix in ("ing", "ion", "ren", "ed", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3 and not word.endswith("ss"):
            return word[: -len(suffix)]
    return word


STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "for", "to", "in", "on", "at", "with", "by", "from", "about", "as", "into",
    "her", "his", "my", "our", "their", "its", "s", "new", "another", "some", "up",
}
# Words too common to link two events on their own; a match needs at least one other shared word.
GENERIC_WORDS = {stem(w) for w in (
    "kids", "kid", "family", "trip", "show", "lgbtq", "group", "community", "visit", "new",  # from conv-26
    "work", "time", "day", "thing", "friend", "together", "project", "plan", "start", "make", "try", "play",
)}


def content_words(name: str) -> set[str]:
    """Stemmed content words of a name."""
    return {stem(w) for w in re.findall(r"[a-z0-9]+", name.lower()) if w not in STOPWORDS}


def people(ev: dict) -> set[str]:
    """The event's people, stripped and lowercased."""
    return {p.strip().lower() for p in ev["people"]}


def outcome_note(outcome_name: str, shared: set[str]) -> str:
    """The outcome name minus the words it shares with the plan, or the full name if fewer than two content words remain (rule 6)."""
    kept = []
    for tok in outcome_name.split():
        if content_words(tok) and content_words(tok) <= shared:
            while kept and not content_words(kept[-1]):  # drop "for", "at an" left in front of a removed word
                kept.pop()
        else:
            kept.append(tok)
    while kept and not content_words(kept[0]):
        kept.pop(0)
    while kept and not content_words(kept[-1]):
        kept.pop()
    note = " ".join(kept)
    return note if len(content_words(note)) >= 2 else outcome_name.strip()


def default_events(conv_id: str) -> Path:
    """Path of <conv>_events_corrected.json if it exists, else <conv>_events_resolved.json."""
    corrected = OUT_DIR / f"{conv_id}_events_corrected.json"
    return corrected if corrected.exists() else OUT_DIR / f"{conv_id}_events_resolved.json"


def name_words(conv_id: str, payload: dict) -> set[str]:
    """Stemmed words of person names: both LoCoMo speakers, plus all-capitalized people entries ("Nate",
    "The Fireworks") and possessive owners ("Melanie's kids" -> melanie, "James' mother" -> james)."""
    names = []
    for sample in json.loads(DATA_PATH.read_text(encoding="utf-8")):
        if sample["sample_id"] == conv_id:
            names += [sample["conversation"]["speaker_a"], sample["conversation"]["speaker_b"]]
    for session in payload.values():
        for ev in session["events"]:
            for person in ev["people"]:
                if all(w[0].isupper() and not w.isupper() for w in person.split()):  # not "Andrew's GF"
                    names.append(person)
                names += re.findall(r"\b([A-Z][a-z]+)'s?(?!\w)", person.replace("’", "'"))
    return set().union(*map(content_words, names))


def load_events(path: Path, conv_id: str) -> list[dict]:
    """Read an events JSON into a flat list, adding session number, session day and name content words (person names removed)."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    names = name_words(conv_id, payload)
    events = []
    for n, session in payload.items():
        day = session_day(session["date"])
        for ev in session["events"]:
            words = content_words(ev["name"]) - names
            events.append({**ev, "session": int(n), "session_day": day, "words": words})
    return events


def matches(a: dict, b: dict) -> tuple[set[str], set[str]]:
    """(shared people, shared words); empty shared words unless at least one of them is non-generic."""
    shared_words = a["words"] & b["words"]
    return people(a) & people(b), shared_words if shared_words - GENERIC_WORDS else set()


def link(events: list[dict]) -> tuple[list[dict], dict]:
    """Apply the linking rules to all events; return the CSV rows and a stats dict."""
    plans = [e for e in events if e["status"] == "planned"]
    occurred = [e for e in events if e["status"] == "occurred"]
    rows, stats = [], {"plans": len(plans), "linked": [], "no_outcome": [], "flagged": []}

    for plan in plans:
        earlier = [p for p in plans if p["session"] < plan["session"] and all(matches(plan, p))]
        if earlier:
            stats["flagged"].append(plan)
            rows.append({
                "plan_id": plan["event_id"], "plan_name": plan["name"], "plan_session": plan["session"],
                "outcome_id": "", "outcome_name": "", "outcome_session": "", "outcome_date": "",
                "shared_people": "", "shared_words": "",
                "outcome_note": "duplicate of " + "; ".join(f"{p['event_id']} ({p['name']})" for p in earlier),
                "flag": "possible_duplicate_plan", "correct": "",
            })
            continue

        window = resolved_span(plan["date_resolved"])
        if window is not None and window[1] < plan["session_day"]:  # rule 2b: date the plan was made
            window = None
        found = []
        for out in occurred:
            if out["session"] <= plan["session"]:
                continue
            shared_people, shared_words = matches(plan, out)
            if not (shared_people and shared_words):
                continue
            if window is not None:
                span = resolved_span(out["date_resolved"]) or (out["session_day"], out["session_day"])
                if not (window[0] <= span[0] and span[1] <= window[1]):
                    continue
            else:
                span = resolved_span(out["date_resolved"])
                if span is not None and span[1] < plan["session_day"]:  # rule 3b: happened before the plan
                    continue
            found.append(out)
            rows.append({
                "plan_id": plan["event_id"], "plan_name": plan["name"], "plan_session": plan["session"],
                "outcome_id": out["event_id"], "outcome_name": out["name"], "outcome_session": out["session"],
                "outcome_date": out["date_resolved"] or f"{out['session_day'].isoformat()} (session)",
                "shared_people": ";".join(sorted(shared_people)), "shared_words": ";".join(sorted(shared_words)),
                "outcome_note": outcome_note(out["name"], shared_words), "flag": "", "correct": "",
            })
        stats["linked" if found else "no_outcome"].append(plan)
    return rows, stats


def carry_labels(labels: Path, rows: list[dict]) -> None:
    """Copy `correct` from an earlier hand-checked CSV onto matching edges; report new and dropped edges."""
    with labels.open(encoding="utf-8") as f:
        old = {(r["plan_id"], r["outcome_id"]): r for r in csv.DictReader(f) if r["outcome_id"]}
    edges = {(r["plan_id"], r["outcome_id"]): r for r in rows if r["outcome_id"]}
    carried = 0
    for key, r in edges.items():
        if key in old and old[key]["correct"].strip():
            r["correct"] = old[key]["correct"].strip()
            carried += 1
    new = sorted(edges.keys() - old.keys())
    dropped = sorted(k for k in old.keys() - edges.keys())

    print(f"\nLabels from {labels.name}: {carried} carried over")
    print(f"  new edges (need checking): {len(new)}")
    for k in new:
        print(f"    + {k[0]} ({edges[k]['plan_name']}) -> {k[1]} ({edges[k]['outcome_name']})")
    print(f"  labeled edges dropped: {len(dropped)}")
    for k in dropped:
        print(f"    - {k[0]} ({old[k]['plan_name']}) -> {k[1]} ({old[k]['outcome_name']})  "
              f"label={old[k]['correct'].strip() or 'blank'}")


def diff_against(baseline: Path, rows: list[dict]) -> None:
    """Edges and flags gained or lost relative to an earlier CSV."""
    with baseline.open(encoding="utf-8") as f:
        old = list(csv.DictReader(f))

    def edges(rs: list[dict]) -> dict:
        return {(r["plan_id"], r["outcome_id"]): r for r in rs if r["outcome_id"]}

    def flags(rs: list[dict]) -> dict:
        return {r["plan_id"]: r for r in rs if r["flag"]}

    print(f"\nDiff vs {baseline.name}:")
    for label, before, after in (("edges", edges(old), edges(rows)), ("flags", flags(old), flags(rows))):
        for verb, sign, keys, source in (("removed", "-", before.keys() - after.keys(), before),
                                         ("added", "+", after.keys() - before.keys(), after)):
            print(f"  {label} {verb}: {len(keys)}")
            for k in sorted(keys):
                r = source[k]
                print(f"    {sign} {r['plan_id']} ({r['plan_name']})"
                      + (f" -> {r['outcome_id']} ({r['outcome_name']})" if label == "edges" else ""))


def main() -> None:
    """Command line: link one conversation, carry hand labels, and write out/<conv>_outcome_links.csv."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--conv", default="conv-26")
    ap.add_argument("--events", help="events JSON (default: out/<conv>_events_corrected.json, else _resolved.json)")
    ap.add_argument("--labels", help="hand-checked CSV to carry `correct` from (default: out/<conv>_outcome_links_checked.csv)")
    ap.add_argument("--baseline", default="v1", help="diff against <conv>_outcome_links_<baseline>.csv if it exists")
    args = ap.parse_args()

    events_path = Path(args.events) if args.events else default_events(args.conv)
    labels = Path(args.labels) if args.labels else OUT_DIR / f"{args.conv}_outcome_links_checked.csv"
    print(f"Events: {events_path}")
    rows, stats = link(load_events(events_path, args.conv))
    if labels.exists():
        carry_labels(labels, rows)
    else:
        print(f"\nNo labels file at {labels}; `correct` left blank")
    dst = OUT_DIR / f"{args.conv}_outcome_links.csv"
    if dst.resolve() == labels.resolve():
        raise SystemExit(f"Refusing to overwrite the labels file {labels}")
    with dst.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    edges = [r for r in rows if r["outcome_id"]]
    print(f"\n{stats['plans']} planned events: {len(stats['linked'])} linked, {len(stats['no_outcome'])} with no outcome, "
          f"{len(stats['flagged'])} flagged as possible duplicates")
    print(f"{len(edges)} OutcomeOf edges proposed\n")
    for r in rows:
        if r["flag"]:
            print(f"  FLAG  {r['plan_id']:16} {r['plan_name'][:32]:32} {r['outcome_note']}")
        else:
            print(f"  {r['plan_id']:16} {r['plan_name'][:28]:28} -> {r['outcome_id']:16} {r['outcome_name'][:36]:36} "
                  f"{r['outcome_date']:24} [{r['shared_words']}] note={r['outcome_note']!r}")
    print("\n  no outcome: " + ", ".join(f"{p['event_id']} ({p['name']})" for p in stats["no_outcome"]))

    required = [("conv-26_s2_e2", "conv-26_s4_e3"), ("conv-26_s5_e2", "conv-26_s8_e1"), ("conv-26_s2_e3", "conv-26_s19_e1")]
    if args.conv == "conv-26":
        pairs = {(r["plan_id"], r["outcome_id"]) for r in edges}
        print("\nRequired pairs:")
        for plan_id, out_id in required:
            print(f"  {'found  ' if (plan_id, out_id) in pairs else 'MISSING'} {plan_id} -> {out_id}")
    marks = [r["correct"].lower() for r in edges]
    yes, no = marks.count("y"), marks.count("n")
    print(f"\nPrecision so far: {yes}/{yes + no} = {yes / (yes + no):.1%}" if yes + no else "\nPrecision so far: no labels",
          f"({len(edges) - yes - no} unlabeled)")
    baseline = OUT_DIR / f"{args.conv}_outcome_links_{args.baseline}.csv"
    if baseline.exists():
        diff_against(baseline, rows)
    print(f"\nSaved {dst}")


if __name__ == "__main__":
    main()
