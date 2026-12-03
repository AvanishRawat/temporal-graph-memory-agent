"""Second extraction pass: ask the model only for events the first pass (event_probe.py) MISSED.

For each session the model gets the session turns (same format as event_probe.py) plus the names already
extracted for that session, and returns only new events, in the same JSON fields. Candidates are then dropped if they
duplicate an existing event of the same session: same name after lowercasing/trimming, or embedding cosine >= --threshold.
Existing event IDs ({conv}_s{n}_e{i}) are never changed: --merge appends new events at the END of each session.

    python ingestion/second_pass.py --conv conv-26                 # model calls -> out/<conv>_events_secondpass.json
    python ingestion/second_pass.py --conv conv-26 --rededupe      # redo the dedup from saved candidates, no model calls
    python ingestion/second_pass.py --conv conv-26 --merge         # back up, then append into out/<conv>_events.json
    python ingestion/second_pass.py --conv conv-26 --verify        # old events in _resolved/_corrected == backup?

Outputs (ingestion/out/):
    <conv>_events_secondpass.json             kept new events only, same layout as <conv>_events.json
    <conv>_secondpass_candidates.json         every candidate with keep/drop reason, nearest existing name, similarity,
                                              and the per-session model attempts (for audit and --rededupe)
Embedder: all-MiniLM-L6-v2 via sentence-transformers if importable, otherwise nomic-embed-text through Ollama
(the 0.85 threshold was chosen for MiniLM; check the drops if nomic is used).
"""
import argparse
import json
import math
import os
import re
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ingestion"))
import event_probe as ep  # noqa: E402  (loads .env; reuses SYSTEM prompt, ProbeResult, parse_result, check_status)

OUT_DIR = ROOT / "ingestion" / "out"
BACKUP_DIR = OUT_DIR / "backup_secondpass"
MODEL = "qwen2.5-7b-16k"
MAX_TOKENS = 1500
GENERIC = {"", "event", "watching", "talking", "chat", "conversation"}  # empty or content-free names

FOCUS = """Some events from this conversation were already extracted. They are listed below.
Find events that are NOT in the list. Look especially for:
- dated activities ("last week", "yesterday", "last Friday", "last year")
- things made, bought, received or attended (a plate made in class, figurines bought, a meetup, a concert)
- milestones (adoptions, moves, starting or finishing something)
- facts with a duration or "N years ago" ("known these friends for 4 years", "painted that last year")
Do not repeat or rephrase any event that is already listed. If nothing is missing, answer {"events": []}."""
RETRY_NOTE = "\nKeep the answer short: at most 8 events, each listed once."


def ollama_host() -> str:
    """OLLAMA_BASE_URL without its trailing /v1 (for Ollama's native /api endpoints)."""
    return re.sub(r"/v1/?$", "", os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11500/v1"))


def build_messages(conv: dict, n: int, existing: list[str], retry: bool) -> list[dict]:
    """Chat messages for one session: the event_probe SYSTEM prompt, the turns, FOCUS and the already-extracted names."""
    date_text = conv[f"session_{n}_date_time"]
    lines = [f'[{t["dia_id"]}] {t["speaker"]}: {t["text"]}' for t in conv[f"session_{n}"]]
    listed = "\n".join(f"- {name}" for name in existing) or "- (none)"
    user = (f"Conversation date: {date_text}\n\n" + "\n".join(lines)
            + f"\n\n{FOCUS}\n\nAlready extracted:\n{listed}" + (RETRY_NOTE if retry else ""))
    return [{"role": "system", "content": ep.SYSTEM}, {"role": "user", "content": user}]


def call_model(client, messages: list[dict]) -> tuple[str, str]:
    """Call MODEL at temperature 0 with the ProbeResult JSON schema; return (reply text, finish_reason)."""
    schema = {"name": "events", "schema": ep.ProbeResult.model_json_schema(), "strict": True}
    resp = client.chat.completions.create(
        model=MODEL, messages=messages, temperature=0, max_tokens=MAX_TOKENS,
        response_format={"type": "json_schema", "json_schema": schema},
    )
    return resp.choices[0].message.content, resp.choices[0].finish_reason


def looks_looped(events: list) -> bool:
    """True if there are 6+ events and at most half the names are distinct (the model repeated itself)."""
    names = [e.name.strip().lower() for e in events]
    return len(names) >= 6 and len(set(names)) <= len(names) / 2


def extract_session(client, conv: dict, n: int, existing: list[str]) -> tuple[list, list[dict]]:
    """First try; one retry (with a 'keep it short' note) if the reply was cut off, unparseable or repetitive."""
    attempts = []
    for retry in (False, True):
        start = time.time()
        try:
            raw, finish = call_model(client, build_messages(conv, n, existing, retry))
        except Exception as exc:  # noqa: BLE001  timeout / server error
            attempts.append({"retry": retry, "error": f"model call failed: {exc}", "seconds": round(time.time() - start)})
            continue
        secs = round(time.time() - start)
        try:
            events = ep.parse_result(raw).events
        except Exception as exc:  # noqa: BLE001
            attempts.append({"retry": retry, "finish": finish, "seconds": secs,
                             "error": f"could not parse: {str(exc)[:160]}", "raw_head": raw[:300]})
            continue
        if finish == "length" or looks_looped(events):
            attempts.append({"retry": retry, "finish": finish, "seconds": secs, "error": "looped",
                             "n_events": len(events), "raw_head": raw[:300]})
            continue
        attempts.append({"retry": retry, "finish": finish, "seconds": secs, "n_events": len(events)})
        return events, attempts
    return [], attempts


class Embedder:
    def __init__(self):
        try:
            from sentence_transformers import SentenceTransformer
            self.st = SentenceTransformer("all-MiniLM-L6-v2")
            self.name = "all-MiniLM-L6-v2"
        except ImportError:
            self.st = None
            self.name = "nomic-embed-text (Ollama; sentence-transformers not installed)"
        self.cache: dict[str, list[float]] = {}

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embeddings for texts, computing (and caching) only the ones not seen before."""
        todo = [t for t in dict.fromkeys(texts) if t not in self.cache]
        if todo:
            if self.st is not None:
                vecs = self.st.encode(todo).tolist()
            else:
                import requests
                r = requests.post(f"{ollama_host()}/api/embed", timeout=120,
                                  json={"model": "nomic-embed-text", "input": [f"clustering: {t}" for t in todo]})
                r.raise_for_status()
                vecs = r.json()["embeddings"]
            self.cache.update(zip(todo, vecs, strict=False))
        return [self.cache[t] for t in texts]


def cosine(a: list[float], b: list[float]) -> float:
    """Cosine similarity of two vectors (0 if either has zero length)."""
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)) or 1.0)


def dedupe(candidates: dict, existing: dict, threshold: float, embedder: Embedder) -> None:
    """Mark each candidate keep/drop in place. Compares with existing events of the same session and with
    earlier kept candidates of that session."""
    for n, cands in candidates.items():
        prior = [e["name"] for e in existing.get(n, {}).get("events", [])]
        for c in cands:
            key = c["name"].strip().lower()
            c.update(keep=False, nearest=None, similarity=None, reason=None)
            if key in GENERIC:
                c["reason"] = "generic or empty name"
                continue
            if key in {p.strip().lower() for p in prior}:
                c.update(reason="same name as existing", nearest=c["name"], similarity=1.0)
                continue
            if prior:
                vec, *pvecs = embedder.embed([c["name"]] + prior)
                sims = [cosine(vec, p) for p in pvecs]
                best = max(range(len(sims)), key=sims.__getitem__)
                c.update(nearest=prior[best], similarity=round(sims[best], 3))
                if sims[best] >= threshold:
                    c["reason"] = f"similar to existing (>= {threshold})"
                    continue
            c.update(keep=True, reason="new")
            prior.append(c["name"])  # later candidates must also differ from this one


def write_outputs(conv_id: str, conv: dict, candidates: dict, attempts: dict, meta: dict) -> None:
    """Write out/<conv>_events_secondpass.json (kept events) and _secondpass_candidates.json, and print each candidate."""
    kept = {}
    for n in sorted(candidates, key=int):
        evs = [{k: c[k] for k in ("name", "status", "date_wording", "date_resolved", "people", "evidence")}
               for c in candidates[n] if c["keep"]]
        if evs:
            kept[n] = {"date": conv[f"session_{n}_date_time"], "events": evs}
    (OUT_DIR / f"{conv_id}_events_secondpass.json").write_text(json.dumps(kept, indent=2), encoding="utf-8")
    (OUT_DIR / f"{conv_id}_secondpass_candidates.json").write_text(
        json.dumps({"meta": meta, "candidates": candidates, "attempts": attempts}, indent=2, ensure_ascii=False),
        encoding="utf-8")
    total = sum(len(s["events"]) for s in kept.values())
    n_cand = sum(len(v) for v in candidates.values())
    print(f"\n{conv_id}: kept {total} of {n_cand} candidates -> {OUT_DIR / f'{conv_id}_events_secondpass.json'}")
    for n in sorted(candidates, key=int):
        for c in candidates[n]:
            mark = "KEEP" if c["keep"] else "drop"
            sim = f"{c['similarity']:.2f}" if c["similarity"] is not None else "  - "
            print(f"  s{n:>2} {mark} {c['name'][:50]:50} | {c['status']:8} | {str(c['date_wording'])[:18]:18} | "
                  f"{','.join(c['evidence'])[:22]:22} | sim {sim} {('~ ' + c['nearest'][:35]) if c['nearest'] else ''}"
                  f"{'' if c['keep'] else '  [' + c['reason'] + ']'}")


def run(conv_id: str, threshold: float) -> None:
    """Run the second pass on every session of a conversation (model calls), dedupe the candidates and write the outputs."""
    from openai import OpenAI

    client = OpenAI(api_key="ollama", base_url=os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11500/v1"),
                    max_retries=0, timeout=300)
    data = json.loads(ep.DATA_PATH.read_text(encoding="utf-8"))
    conv = next(c for c in data if c["sample_id"] == conv_id)["conversation"]
    existing = json.loads((OUT_DIR / f"{conv_id}_events.json").read_text(encoding="utf-8"))
    sessions = sorted(int(k.split("_")[1]) for k in conv if k.startswith("session_") and not k.endswith("date_time"))
    embedder = Embedder()
    print(f"Model: {MODEL}  base_url: {client.base_url}  max_tokens: {MAX_TOKENS}  temperature: 0  "
          f"embedder: {embedder.name}  threshold: {threshold}", flush=True)

    candidates, attempts = {}, {}
    for n in sessions:
        names = [e["name"] for e in existing.get(str(n), {}).get("events", [])]
        events, tries = extract_session(client, conv, n, names)
        attempts[str(n)] = tries
        day = datetime.strptime(conv[f"session_{n}_date_time"], "%I:%M %p on %d %B, %Y").date()
        status = "; ".join(f"{'retry' if t['retry'] else 'first'}: {t.get('error') or str(t['n_events']) + ' events'} "
                           f"({t.get('seconds', '?')}s)" for t in tries)
        print(f"s{n:>2}: {status}", flush=True)
        candidates[str(n)] = [{**e.model_dump(), "check": ep.check_status(e, day).strip()} for e in events]
    dedupe(candidates, existing, threshold, embedder)
    write_outputs(conv_id, conv, candidates, attempts,
                  {"model": MODEL, "max_tokens": MAX_TOKENS, "embedder": embedder.name, "threshold": threshold,
                   "run_at": datetime.now().isoformat(timespec="seconds")})


def rededupe(conv_id: str, threshold: float) -> None:
    """Redo the dedupe from the saved candidates file with a new threshold; no model calls."""
    saved = json.loads((OUT_DIR / f"{conv_id}_secondpass_candidates.json").read_text(encoding="utf-8"))
    data = json.loads(ep.DATA_PATH.read_text(encoding="utf-8"))
    conv = next(c for c in data if c["sample_id"] == conv_id)["conversation"]
    existing = json.loads((OUT_DIR / f"{conv_id}_events.json").read_text(encoding="utf-8"))
    embedder = Embedder()
    print(f"Re-dedupe only (no model calls). embedder: {embedder.name}  threshold: {threshold}")
    dedupe(saved["candidates"], existing, threshold, embedder)
    write_outputs(conv_id, conv, saved["candidates"], saved["attempts"],
                  {**saved["meta"], "embedder": embedder.name, "threshold": threshold})


def merge(conv_id: str) -> None:
    """Back up the events files, then append the kept second-pass events to the end of each session in out/<conv>_events.json."""
    main_path = OUT_DIR / f"{conv_id}_events.json"
    new = json.loads((OUT_DIR / f"{conv_id}_events_secondpass.json").read_text(encoding="utf-8"))
    BACKUP_DIR.mkdir(exist_ok=True)
    for suffix in ("", "_resolved", "_corrected"):
        src, dst = OUT_DIR / f"{conv_id}_events{suffix}.json", BACKUP_DIR / f"{conv_id}_events{suffix}.json"
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)
            print(f"backed up {src.name}")
    backup = json.loads((BACKUP_DIR / f"{conv_id}_events.json").read_text(encoding="utf-8"))
    current = json.loads(main_path.read_text(encoding="utf-8"))
    if current != backup:
        raise SystemExit(f"{main_path.name} differs from its backup (already merged?). Nothing written.")
    for n, s in new.items():
        if n not in current:
            current[n] = {"date": s["date"], "events": []}
        current[n]["events"] = current[n]["events"] + s["events"]  # append: existing positions unchanged
        print(f"  s{n}: +{len(s['events'])} (now {len(current[n]['events'])})")
    ordered = {k: current[k] for k in sorted(current, key=int)}
    for n, s in backup.items():
        assert ordered[n]["events"][:len(s["events"])] == s["events"]
    main_path.write_text(json.dumps(ordered, indent=2), encoding="utf-8")
    print(f"Merged {sum(len(s['events']) for s in new.values())} events into {main_path}")


def verify(conv_id: str) -> None:
    """Check that every old event in _resolved/_corrected matches its backup; exit 0 if so, 1 otherwise."""
    ok = True
    for suffix in ("_resolved", "_corrected"):
        new_p, old_p = OUT_DIR / f"{conv_id}_events{suffix}.json", BACKUP_DIR / f"{conv_id}_events{suffix}.json"
        if not old_p.exists():
            print(f"{suffix}: no backup, skipped")
            continue
        new, old = (json.loads(p.read_text(encoding="utf-8")) for p in (new_p, old_p))
        nd = {e["event_id"]: e for s in new.values() for e in s["events"]}
        od = {e["event_id"]: e for s in old.values() for e in s["events"]}
        missing = [i for i in od if i not in nd]
        changed = [i for i in od if i in nd and nd[i] != od[i]]
        ok &= not missing and not changed
        print(f"{conv_id}{suffix}: {len(od)} old events, {len(nd) - len(od)} added, "
              f"missing {missing or 'none'}, changed {changed or 'none'}")
        for i in changed:
            print(f"   {i}: " + ", ".join(f"{k}: {od[i].get(k)!r} -> {nd[i].get(k)!r}"
                                         for k in sorted(set(od[i]) | set(nd[i])) if od[i].get(k) != nd[i].get(k)))
    print("VERIFY OK" if ok else "VERIFY FAILED")
    raise SystemExit(0 if ok else 1)


def main() -> None:
    """Command line: run (default), --rededupe, --merge or --verify for one conversation."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--conv", default="conv-26")
    ap.add_argument("--threshold", type=float, default=0.85)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--rededupe", action="store_true")
    mode.add_argument("--merge", action="store_true")
    mode.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    if a.rededupe:
        rededupe(a.conv, a.threshold)
    elif a.merge:
        merge(a.conv)
    elif a.verify:
        verify(a.conv)
    else:
        run(a.conv, a.threshold)


if __name__ == "__main__":
    main()
