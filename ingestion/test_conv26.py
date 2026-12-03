"""Pilot test: ingest the first sessions of LoCoMo conv-26 into Graphiti with our entity schema.

Run from the repo root with the venv active:
    python ingestion/test_conv26.py --dry-run         # no LLM calls: shows what would be ingested
    python ingestion/test_conv26.py --sessions 1-4    # real run (needs a working OPENAI_API_KEY)
    python ingestion/test_conv26.py --conv conv-30 --sessions 1-2   # any other LoCoMo conversation

Model choice comes from .env (default is OpenAI):
    LLM_PROVIDER=ollama                 # use a local Ollama model instead of OpenAI (no API key, no cost)
    OLLAMA_MODEL=qwen2.5:7b             # chat model used for extraction (must be pulled already)
    OLLAMA_EMBED_MODEL=nomic-embed-text # embedding model
    OLLAMA_EMBED_DIM=768                # must match the embedding model
    OLLAMA_BASE_URL=http://localhost:11434/v1

Pilot goal for conv-26: see whether the May plan (D2:7, "thinking about going camping next
month") and the June report (D4:6 / D4:8, "took my fam camping in the mountains last week")
end up as two Event nodes or one, and what status / dates the Events get.
Everything is written under its own group_id (default Avanish_conv26_pilot), so it does not
mix with teammates' data. The plan/outcome rules live in the Event docstring in
graph_schema/entities.py, not here.
"""
import argparse
import asyncio
import json
import logging
import os
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")
# Neo4j warns "property does not exist" on every query while the group is still empty; hide that noise.
logging.getLogger("neo4j.notifications").setLevel(logging.ERROR)

from graph_schema.entities import EDGE_TYPE_MAP, EDGE_TYPES, ENTITY_TYPES  # noqa: E402

DATA_PATH = ROOT / "flat_rag_baseline" / "data" / "locomo10.json"
DEFAULT_CONV = "conv-26"


def parse_sessions(spec: str) -> list[int]:
    """'1-4' -> [1, 2, 3, 4];  '1,3,9' -> [1, 3, 9]."""
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return sorted(set(out))


def default_group(conv_id: str) -> str:
    """conv-26 -> Avanish_conv26_pilot (group ids allow letters, digits, - and _)."""
    return f"Avanish_{conv_id.replace('-', '')}_pilot"


def load_conversation(conv_id: str) -> dict:
    """The 'conversation' dict of one LoCoMo sample from DATA_PATH."""
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    return next(c for c in data if c["sample_id"] == conv_id)["conversation"]


def parse_timestamp(text: str) -> datetime:
    """'1:56 pm on 8 May, 2023' -> timezone-aware UTC datetime."""
    return datetime.strptime(text, "%I:%M %p on %d %B, %Y").replace(tzinfo=timezone.utc)


def extraction_instructions(conv: dict, date_text: str) -> str:
    """Only the per-session context that a static docstring cannot carry (who is speaking, and when).
    Rules about plans, outcomes and ongoing states live in the entity docstrings."""
    return (
        f"This is a conversation between {conv['speaker_a']} and {conv['speaker_b']}. "
        f"It took place at: {date_text}. "
        "Resolve relative time phrases such as 'last week' or 'next month' against that date."
    )


def build_episode(conv: dict, conv_id: str, n: int) -> dict:
    """One session as a Graphiti episode dict (name, body text, description, reference time, turn count)."""
    date_text = conv[f"session_{n}_date_time"]
    lines = []
    for turn in conv[f"session_{n}"]:
        line = f'{turn["speaker"]}: {turn["text"]}'
        if turn.get("blip_caption"):
            line += f' [shared a photo: {turn["blip_caption"]}]'
        lines.append(line)
    return {
        "name": f"{conv_id}_session_{n}",
        "body": "\n".join(lines),
        "description": f"LoCoMo {conv_id} session {n}: {conv['speaker_a']} and {conv['speaker_b']} chatting on {date_text}",
        "reference_time": parse_timestamp(date_text),
        "date_text": date_text,
        "turns": len(lines),
    }


def check_ollama(base_url: str, models: list[str]) -> None:
    """Fail early with a clear message if Ollama is not running or a model is not pulled."""
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    try:
        with urllib.request.urlopen(f"{root}/api/tags", timeout=5) as resp:
            have = {m["name"] for m in json.load(resp).get("models", [])}
    except Exception as exc:  # noqa: BLE001
        sys.exit(f"Cannot reach Ollama at {root} ({exc}). Is the Ollama app running?")
    for wanted in models:
        if not any(h == wanted or h.split(":")[0] == wanted.split(":")[0] and ":" not in wanted for h in have):
            sys.exit(f"Ollama does not have '{wanted}' yet. Run: ollama pull {wanted}   (installed: {sorted(have)})")


def build_graphiti(driver):
    """OpenAI by default; a local Ollama model when LLM_PROVIDER=ollama.
    Graphiti defaults the LLM, the embedder AND the reranker to OpenAI, so all three are replaced for Ollama."""
    from graphiti_core import Graphiti

    if os.environ.get("LLM_PROVIDER", "openai").lower() == "ollama":
        from graphiti_core.cross_encoder.openai_reranker_client import OpenAIRerankerClient
        from graphiti_core.embedder.openai import OpenAIEmbedder, OpenAIEmbedderConfig
        from graphiti_core.llm_client.config import LLMConfig
        from graphiti_core.llm_client.openai_generic_client import OpenAIGenericClient

        base = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1")
        model = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")
        embed_model = os.environ.get("OLLAMA_EMBED_MODEL", "nomic-embed-text")
        embed_dim = int(os.environ.get("OLLAMA_EMBED_DIM", "768"))
        check_ollama(base, [model, embed_model])

        cfg = LLMConfig(api_key="ollama", model=model, small_model=model, base_url=base)
        graphiti = Graphiti(
            graph_driver=driver,
            llm_client=OpenAIGenericClient(config=cfg),
            embedder=OpenAIEmbedder(
                config=OpenAIEmbedderConfig(
                    api_key="ollama", embedding_model=embed_model, embedding_dim=embed_dim, base_url=base
                )
            ),
            cross_encoder=OpenAIRerankerClient(config=cfg),  # not used during ingestion
        )
        return graphiti, f"ollama:{model} + {embed_model}({embed_dim})"

    if not os.environ.get("OPENAI_API_KEY", "").startswith("sk-"):
        sys.exit("OPENAI_API_KEY in .env is missing or still a placeholder. "
                 "Add a real key, or set LLM_PROVIDER=ollama to use a local model.")
    return Graphiti(graph_driver=driver), "openai (Graphiti defaults)"


def show(result, n: int) -> None:
    """Print the nodes and edges Graphiti extracted for one session."""
    print(f"\n=== session {n}: {len(result.nodes)} nodes, {len(result.edges)} edges ===")
    for node in result.nodes:
        kinds = [label for label in node.labels if label != "Entity"] or ["(untyped)"]
        attrs = {k: v for k, v in (node.attributes or {}).items() if v not in (None, "")}
        print(f"  NODE {node.name} {kinds} {attrs if attrs else ''}")
    for edge in result.edges:
        print(f"  EDGE {edge.name}: {edge.fact} | valid_at={edge.valid_at} invalid_at={edge.invalid_at}")


async def run(sessions: list[int], group_id: str, conv: dict, conv_id: str, grep: str) -> None:
    """Ingest the given sessions into Graphiti under group_id, in date order, printing what each produced."""
    from graphiti_core.driver.neo4j_driver import Neo4jDriver
    from graphiti_core.nodes import EpisodeType

    driver = Neo4jDriver(
        uri=os.environ["NEO4J_URI"],
        user=os.environ["NEO4J_USER"],
        password=os.environ["NEO4J_PASSWORD"],
        database=os.environ.get("NEO4J_DATABASE", "neo4j"),
    )
    graphiti, model_label = build_graphiti(driver)
    print(f"Using model: {model_label}  |  group id: {group_id}")
    try:
        await graphiti.build_indices_and_constraints()
        for n in sessions:  # strictly in date order: Graphiti uses earlier episodes as context
            ep = build_episode(conv, conv_id, n)
            print(f"\nIngesting {ep['name']} ({ep['turns']} turns, {ep['date_text']}) ...")
            start = time.time()
            result = await graphiti.add_episode(
                name=ep["name"],
                episode_body=ep["body"],
                source_description=ep["description"],
                reference_time=ep["reference_time"],
                source=EpisodeType.message,
                group_id=group_id,
                entity_types=ENTITY_TYPES,
                edge_types=EDGE_TYPES,
                edge_type_map=EDGE_TYPE_MAP,
                custom_extraction_instructions=extraction_instructions(conv, ep["date_text"]),
            )
            print(f"  done in {time.time() - start:.0f}s")
            show(result, n)

        async def query(cypher: str, **params):
            return (await driver.execute_query(cypher, params={"g": group_id, **params})).records

        print("\n\n##### NODE LABELS IN THIS GROUP (how many of each type) #####")
        for r in await query(
            "MATCH (n:Entity {group_id: $g}) UNWIND labels(n) AS label "
            "RETURN label, count(*) AS n ORDER BY n DESC"
        ):
            print(f"  {r['label']}: {r['n']}")

        print("\n##### EVENT NODES #####")
        records = await query(
            "MATCH (n:Event {group_id: $g}) "
            "RETURN n.name AS name, n.status AS status, n.date_wording AS wording, "
            "n.date_resolved AS resolved ORDER BY n.name"
        )
        for r in records:
            print(f"  {r['name']} | status={r['status']} | wording={r['wording']} | resolved={r['resolved']}")
        print(f"  ({len(records)} Event nodes)")

        print("\n##### EDGES BETWEEN TWO EVENT NODES #####")
        records = await query(
            "MATCH (a:Event {group_id: $g})-[r:RELATES_TO]->(b:Event) "
            "RETURN a.name AS a, r.name AS rel, r.fact AS fact, b.name AS b"
        )
        for r in records:
            print(f"  {r['a']} -[{r['rel']}]-> {r['b']} | {r['fact']}")
        if not records:
            print("  (none)")

        if grep:
            print(f"\n##### NODES MENTIONING '{grep}' #####")
            for r in await query(
                "MATCH (n:Entity {group_id: $g}) WHERE toLower(n.name) CONTAINS $kw "
                "RETURN n.name AS name, labels(n) AS labels, n.status AS status",
                kw=grep.lower(),
            ):
                kinds = [x for x in r["labels"] if x != "Entity"] or ["(untyped)"]
                print(f"  {r['name']} {kinds} status={r['status']}")
            print(f"\n##### FACTS MENTIONING '{grep}' #####")
            for r in await query(
                "MATCH (a:Entity)-[r:RELATES_TO {group_id: $g}]->(b:Entity) "
                "WHERE toLower(r.fact) CONTAINS $kw "
                "RETURN a.name AS a, r.name AS rel, b.name AS b, r.fact AS fact, r.valid_at AS valid_at",
                kw=grep.lower(),
            ):
                print(f"  {r['a']} -[{r['rel']}]-> {r['b']} | valid_at={r['valid_at']} | {r['fact']}")

        print(
            "\nLook for: is the May camping PLAN a different node from the June camping REPORT? "
            "Do they have the right type, status and date? Which entities came out untyped?"
        )
    finally:
        await graphiti.close()


def main() -> None:
    """Command line: dry run (show the episodes) or ingest the chosen sessions into Graphiti."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--conv", default=DEFAULT_CONV, help="LoCoMo sample id, e.g. conv-26")
    ap.add_argument("--sessions", default="1-4", help="e.g. 1-4 or 1,2,9")
    ap.add_argument("--grep", default="camp", help="keyword to search nodes and facts for at the end ('' to skip)")
    ap.add_argument("--group-id", default=None, help="letters, digits, - and _ only (default Avanish_<conv>_pilot)")
    ap.add_argument("--dry-run", action="store_true", help="show what would be ingested; no LLM calls")
    args = ap.parse_args()

    conv = load_conversation(args.conv)
    group_id = args.group_id or default_group(args.conv)
    sessions = parse_sessions(args.sessions)

    if args.dry_run:
        print("EXTRACTION INSTRUCTIONS (example):\n ", extraction_instructions(conv, conv["session_1_date_time"]), "\n")
        for n in sessions:
            ep = build_episode(conv, args.conv, n)
            print(f"{ep['name']}: {ep['turns']} turns | reference_time={ep['reference_time'].isoformat()}")
            for line in ep["body"].split("\n")[:2]:
                print("    ", line[:110])
        print(f"\nDry run OK. Group id would be: {group_id}")
        return

    asyncio.run(run(sessions, group_id, conv, args.conv, args.grep))


if __name__ == "__main__":
    main()