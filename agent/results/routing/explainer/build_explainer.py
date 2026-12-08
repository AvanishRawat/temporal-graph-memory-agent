"""Build explainer.html (the visual project explainer) from explainer_template.html, inlining one conversation's
real Layer 2 memory (sessions, events, cascade plan -> outcome links) for its timeline graphic, and the example
questions from ../demo/demo_data.json (route, retrieved turns, both systems' saved answers) for the question explorer.
No model calls.

    python agent/results/routing/explainer/build_explainer.py
"""
import csv
import json
import re
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "ingestion" / "out"
CONV = "conv-26"
HERE = Path(__file__).parent


def day(text):
    """First calendar day in a resolved date ('2023-06-19/2023-06-25', '2023-06', '2023-06-19'); None if only a year."""
    m = re.match(r"(\d{4})-(\d{2})(?:-(\d{2}))?", text or "")
    return f"{m[1]}-{m[2]}-{m[3] or '15'}" if m else None


def examples():
    """The demo questions, trimmed to what the explorer card shows."""
    demo = json.load(open(HERE.parent / "demo" / "demo_data.json", encoding="utf-8"))
    names = demo["systems"]
    out = []
    for q in demo["questions"]:
        r = q["route"]
        match = next((st["match"] for st in r["stages"] if st["id"] == r["query_type"]), None)
        sy = {k: {"answer": q["systems"][n]["answer"], "f1": q["systems"][n]["f1"],
                  "turns": [{"id": t["id"], "speaker": t["speaker"], "text": t["text"][:170]}
                            for t in q["systems"][n]["turns"][:3]],
                  "events": q["systems"][n]["events"][:2]} for k, n in names.items()}
        out.append({"conv": q["conversation_id"], "question": q["question"], "category": q["category"],
                    "gold": q["gold"], "graph": q["chosen"] == names["graph"], "type": r["query_type"],
                    "match": match, "sys": sy})
    return out


def main():
    sessions = json.load(open(OUT / f"{CONV}_events_corrected.json", encoding="utf-8"))
    sess, events = [], []
    for k, s in sorted(sessions.items(), key=lambda kv: int(kv[0])):
        sdate = datetime.strptime(s["date"].split(" on ")[1], "%d %B, %Y").strftime("%Y-%m-%d")
        sess.append({"n": int(k), "date": sdate})
        for e in s["events"]:
            d = day(e.get("date_resolved"))
            events.append({"id": e["event_id"], "name": e["name"], "status": e["status"], "s": int(k),
                           "date": d or sdate, "dated": bool(d), "phrase": e.get("date_wording")})
    links = [{"plan": r["plan_id"], "out": r["outcome_id"]}
             for r in csv.DictReader(open(OUT / f"{CONV}_outcome_links_cascade.csv", encoding="utf-8"))]
    data = {"conv": CONV, "sessions": sess, "events": events, "links": links}
    page = (HERE / "explainer_template.html").read_text(encoding="utf-8")
    inline = json.dumps(data, ensure_ascii=False).replace("</", r"<\/")
    ex = json.dumps(examples(), ensure_ascii=False).replace("</", r"<\/")
    (HERE / "explainer.html").write_text(page.replace("__MEMORY__", inline).replace("__EXAMPLES__", ex), encoding="utf-8")
    print(f"{CONV}: {len(sess)} sessions, {len(events)} events, {len(links)} links -> explainer.html")


if __name__ == "__main__":
    main()
