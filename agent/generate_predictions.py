from pathlib import Path
from contextlib import contextmanager
import argparse
import json
import os
import random
import sys
import zlib

import pandas as pd


# ------------------------------------------------------------
# paths
# ------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "flat_rag_baseline"
RESULTS = ROOT / "agent" / "results"

# Sebastian's modules use imports such as:
# from evaluate import ...
# from graph_systems import ...
# so add the baseline directory without modifying his files.
sys.path.insert(0, str(BASELINE))
sys.path.insert(0, str(ROOT))


# ------------------------------------------------------------
# existing team code - imported, never modified
# ------------------------------------------------------------

from evaluate import SYSTEMS, load_questions

from generate_answers import (
    build_prompt,
    resolve_choice,
    make_llm,
    context_for,
)

from agent.question_router import route_question


# ------------------------------------------------------------
# configuration
# ------------------------------------------------------------

DEFAULT_CONVERSATIONS = ["conv-26"]
K = 10

# The team's final systems (flat_rag_baseline/results/final/run_info.json).
# Your router sends temporal/lifecycle questions to the final graph system.
GRAPH_SYSTEM = "graph_hybrid_ev3_nd_emb"

# Ordinary questions use the fair, date-formatted flat baseline.
FLAT_SYSTEM = "flat_tfidf_gd"

GRAPH_ROUTES = {
    "historical",
    "current_state",
    "change_detection",
    "plan_outcome",
}

FLAT_ROUTES = {
    "raw_dialogue",
    "general_fact",
}


# ------------------------------------------------------------
# helpers
# ------------------------------------------------------------

@contextmanager
def working_directory(path):
    """
    Temporarily change directories.

    Sebastian's flat_tfidf factory loads:
        results/flat_store_tfidf

    relative to flat_rag_baseline/, so we enter that directory only
    while constructing the team's existing retrieval systems.
    """

    old_cwd = Path.cwd()

    try:
        os.chdir(path)
        yield
    finally:
        os.chdir(old_cwd)


def make_retrievers():
    """
    Construct the two existing team retrieval systems.

    No retrieval logic is recreated here.
    """

    missing = [
        name
        for name in (GRAPH_SYSTEM, FLAT_SYSTEM)
        if name not in SYSTEMS
    ]

    if missing:
        raise RuntimeError(
            f"Missing systems: {missing}. "
            f"Available systems: {list(SYSTEMS)}"
        )

    # flat_tfidf expects paths relative to flat_rag_baseline.
    with working_directory(BASELINE):
        graph_retrieve = SYSTEMS[GRAPH_SYSTEM]()
        flat_retrieve = SYSTEMS[FLAT_SYSTEM]()

    return graph_retrieve, flat_retrieve


def choose_retriever(route_type, graph_retrieve, flat_retrieve):
    """
    Use Khushi's router to choose between the existing retrieval systems.
    """

    if route_type in GRAPH_ROUTES:
        return graph_retrieve, GRAPH_SYSTEM

    if route_type in FLAT_ROUTES:
        return flat_retrieve, FLAT_SYSTEM

    raise ValueError(
        f"Unknown router type: {route_type!r}"
    )


def load_existing_predictions(path):
    """
    Load completed rows so a long full run can resume after interruption.
    """

    if not path.exists():
        return [], set()

    rows = []

    for i, line in enumerate(
        path.read_text(encoding="utf-8").splitlines()
    ):
        if not line.strip():
            continue

        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            # Allow recovery from an interrupted final write.
            if i == len(
                path.read_text(encoding="utf-8").splitlines()
            ) - 1:
                print(
                    "Dropping incomplete final line "
                    "from interrupted run."
                )
                break

            raise

    stale = {
        row.get("retrieval_system")
        for row in rows
    } - {GRAPH_SYSTEM, FLAT_SYSTEM}

    if stale:
        # Never mix answers from different systems in one file.
        raise RuntimeError(
            f"{path.name} has rows from {sorted(map(str, stale))}; "
            "rerun with --restart to replace it."
        )

    done = {
        (
            row["conversation_id"],
            int(row["qa_index"]),
        )
        for row in rows
    }

    return rows, done


# ------------------------------------------------------------
# main evaluation
# ------------------------------------------------------------

def main(limit=None, restart=False, conversations=None):

    conversations = conversations or DEFAULT_CONVERSATIONS
    tag = "-".join(conversations)

    RESULTS.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # shared data
    # --------------------------------------------------------

    turns = pd.read_csv(
        BASELINE
        / "data"
        / "locomo_turns_all.csv"
    )

    questions = load_questions(
        str(
            BASELINE
            / "data"
            / "locomo10.json"
        ),
        conversations=conversations,
    )

    if limit is not None:
        questions = questions.head(limit)

        output = (
            RESULTS
            / f"predictions_full_{tag}_smoke{limit}.jsonl"
        )

        # Smoke tests should always start fresh.
        restart = True

    else:
        output = (
            RESULTS
            / f"predictions_full_{tag}.jsonl"
        )

    # --------------------------------------------------------
    # existing retrieval systems
    # --------------------------------------------------------

    graph_retrieve, flat_retrieve = (
        make_retrievers()
    )

    # --------------------------------------------------------
    # Sebastian's exact shared LLM configuration
    # --------------------------------------------------------

    ask, model = make_llm()

    # --------------------------------------------------------
    # resume handling
    # --------------------------------------------------------

    done = set()

    if restart:
        if output.exists():
            output.unlink()

    elif output.exists():
        rows, done = load_existing_predictions(
            output
        )

        # Rewrite only valid completed rows in case the previous
        # run ended during a write.
        with output.open(
            "w",
            encoding="utf-8",
        ) as f:
            for row in rows:
                f.write(
                    json.dumps(row)
                    + "\n"
                )

        print(
            f"Resuming {output.name}: "
            f"{len(done)} questions already completed."
        )

    # --------------------------------------------------------
    # predictions
    # --------------------------------------------------------

    with output.open(
        "a",
        encoding="utf-8",
    ) as f:

        for q in questions.itertuples():

            key = (
                q.conversation_id,
                q.qa_index,
            )

            if key in done:
                continue

            # ----------------------------------------------
            # 1. YOUR ROUTER
            # ----------------------------------------------

            route = route_question(
                q.question
            )

            route_type = (
                route.query_type
            )

            # ----------------------------------------------
            # 2. YOUR ORCHESTRATION DECISION
            # ----------------------------------------------

            retrieve, system_name = (
                choose_retriever(
                    route_type,
                    graph_retrieve,
                    flat_retrieve,
                )
            )

            # ----------------------------------------------
            # 3. TEAM RETRIEVAL SYSTEM
            # ----------------------------------------------

            ids = retrieve(
                q.question,
                q.conversation_id,
                K,
            )

            # ----------------------------------------------
            # 4. TEAM CONTEXT BUILDER
            #
            # flat_tfidf_gd:
            #   dialogue turns, session dates written like
            #   LoCoMo gold answers
            #
            # graph_hybrid_ev3_nd_emb:
            #   dialogue turns without DATE lines
            #   + event lines with resolved dates, status
            #     and OutcomeOf
            # ----------------------------------------------

            context = context_for(
                retrieve,
                turns,
                q,
                ids,
                K,
            )

            # ----------------------------------------------
            # 5. SEBASTIAN'S SHARED PROMPT
            # ----------------------------------------------

            rng = random.Random(
                zlib.crc32(
                    (
                        f"{q.conversation_id}:"
                        f"{q.qa_index}"
                    ).encode()
                )
            )

            prompt, options = build_prompt(
                q,
                context,
                rng,
            )

            # ----------------------------------------------
            # 6. SHARED QWEN MODEL
            # ----------------------------------------------

            raw_prediction = ask(
                prompt
            )

            prediction = resolve_choice(
                raw_prediction,
                options,
            )

            # ----------------------------------------------
            # 7. SEBASTIAN-COMPATIBLE OUTPUT
            # ----------------------------------------------

            row = {
                "conversation_id":
                    q.conversation_id,

                "qa_index":
                    q.qa_index,

                "question":
                    q.question,

                "category":
                    q.category,

                "prediction":
                    prediction,

                "raw_prediction":
                    raw_prediction,

                "model":
                    model,

                "route":
                    route_type,

                "retrieval_system":
                    system_name,

                "retrieved":
                    ids,
            }

            f.write(
                json.dumps(row)
                + "\n"
            )

            f.flush()

            print(
                f"{q.qa_index:>3} | "
                f"{route_type:<18} | "
                f"{system_name:<18} | "
                f"{prediction}"
            )

    print(
        f"\nwrote {output}"
    )


# ------------------------------------------------------------
# CLI
# ------------------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "limit",
        nargs="?",
        type=int,
        default=None,
        help="Optional number of questions for a smoke test.",
    )

    parser.add_argument(
        "--restart",
        action="store_true",
        help="Delete an existing full prediction file and start over.",
    )

    parser.add_argument(
        "--conversations",
        default=",".join(DEFAULT_CONVERSATIONS),
        help="Comma-separated conversation IDs (default: conv-26).",
    )

    args = parser.parse_args()

    main(
        limit=args.limit,
        restart=args.restart,
        conversations=args.conversations.split(","),
    )