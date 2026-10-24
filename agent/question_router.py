from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from enum import Enum


class QueryType(str, Enum):
    RAW_DIALOGUE = "raw_dialogue"
    CURRENT_STATE = "current_state"
    HISTORICAL = "historical"
    CHANGE_DETECTION = "change_detection"
    PLAN_OUTCOME = "plan_outcome"
    GENERAL_FACT = "general_fact"


@dataclass
class RouteDecision:
    query: str
    query_type: str
    target_layer: int
    layer_name: str
    retrieval_strategy: str
    time_reference: str | None
    fallback_layer: int | None
    reason: str

    def to_dict(self):
        return asdict(self)


RAW_DIALOGUE_PATTERNS = [
    r"\bwhat did\b.*\bsay\b",
    r"\bwhat exactly\b",
    r"\bexact words?\b",
    r"\bquote\b",
    r"\bwording\b",
    r"\bconversation\b",
    r"\bdialogue\b",
    r"\bsession\b",
]

PLAN_OUTCOME_PATTERNS = [
    r"\bplan(?:ned|ning)?\b",
    r"\bintend(?:ed|ing)?\b",
    r"\bgoing to\b",
    r"\bsupposed to\b",
    r"\bhoped? to\b",
    r"\bwanted to\b",
    r"\bfollow(?:ed)? through\b",
    r"\bfell through\b",
    r"\bend(?:ed)? up\b",
    r"\bactually happen(?:ed)?\b",
    r"\boutcome\b",
    r"\bcancel(?:led|ed)?\b",
    r"\boccur(?:red)?\b",
]

CHANGE_PATTERNS = [
    r"\bhow (?:has|did)\b.*\bchang(?:e|ed)\b",
    r"\bchanged over time\b",
    r"\bover time\b",
    r"\bbefore and after\b",
    r"\bcompared (?:with|to)\b",
    r"\bdifference between\b",
    r"\bused to\b.*\b(?:now|currently)\b",
    r"\bevolution\b",
]

CURRENT_PATTERNS = [
    r"\bcurrently\b",
    r"\bcurrent\b",
    r"\bright now\b",
    r"\bnow\b",
    r"\bstill\b",
    r"\blatest\b",
    r"\bmost recent\b",
    r"\bas of now\b",
    r"\banymore\b",
]

HISTORICAL_PATTERNS = [
    r"\bwhen did\b",
    r"\bwhen was\b",
    r"\bwhen were\b",
    r"\bat that time\b",
    r"\bback then\b",
    r"\bpreviously\b",
    r"\bearlier\b",
    r"\bformerly\b",
    r"\bbefore\b",
    r"\bafter\b",
    r"\bin (?:19|20)\d{2}\b",
]

PRECISE_DATE_PATTERNS = [
    r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+\d{1,2}(?:st|nd|rd|th)?(?:,\s*(?:19|20)\d{2})?\b",
    r"\b\d{1,2}[/-]\d{1,2}[/-](?:\d{2}|\d{4})\b",
    r"\b(?:19|20)\d{2}-\d{2}-\d{2}\b",
]


def matches_any(text, patterns):
    return any(re.search(pattern, text, re.IGNORECASE) for pattern in patterns)


def extract_time_reference(text):
    for pattern in PRECISE_DATE_PATTERNS:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return match.group(0)

    year = re.search(r"\b(?:19|20)\d{2}\b", text)
    if year:
        return year.group(0)

    phrases = [
        "currently",
        "right now",
        "now",
        "still",
        "latest",
        "most recent",
        "at that time",
        "back then",
        "previously",
        "earlier",
        "before",
        "after",
    ]

    for phrase in phrases:
        if phrase in text.lower():
            return phrase

    return None


def route_question(query, enable_layer3=False):
    text = " ".join(query.strip().split())

    if not text:
        raise ValueError("query cannot be empty")

    time_reference = extract_time_reference(text)
    has_precise_date = matches_any(text, PRECISE_DATE_PATTERNS)

    # Layer 1: original dialogue / exact evidence
    if matches_any(text, RAW_DIALOGUE_PATTERNS) or (
        has_precise_date
        and matches_any(text, [r"\bon\b", r"\bsession\b", r"\bthat day\b"])
    ):
        return RouteDecision(
            query=text,
            query_type=QueryType.RAW_DIALOGUE.value,
            target_layer=1,
            layer_name="raw_dialogue",
            retrieval_strategy="retrieve_raw_turns",
            time_reference=time_reference,
            fallback_layer=2,
            reason="Question depends on exact dialogue or a specific dated turn.",
        )

    # Layer 2: planned event vs actual outcome
    if matches_any(text, PLAN_OUTCOME_PATTERNS):
        return RouteDecision(
            query=text,
            query_type=QueryType.PLAN_OUTCOME.value,
            target_layer=2,
            layer_name="time_aware_facts_events",
            retrieval_strategy="retrieve_event_and_outcome",
            time_reference=time_reference,
            fallback_layer=1,
            reason="Question asks about a plan, intention, event status, or outcome.",
        )

    # Change across time
    if matches_any(text, CHANGE_PATTERNS):
        if enable_layer3:
            return RouteDecision(
                query=text,
                query_type=QueryType.CHANGE_DETECTION.value,
                target_layer=3,
                layer_name="topic_summaries",
                retrieval_strategy="retrieve_topic_history_then_drill_down",
                time_reference=time_reference,
                fallback_layer=2,
                reason="Question compares a topic across time, so Layer 3 is preferred.",
            )

        return RouteDecision(
            query=text,
            query_type=QueryType.CHANGE_DETECTION.value,
            target_layer=2,
            layer_name="time_aware_facts_events",
            retrieval_strategy="retrieve_all_relevant_facts_ordered_by_time",
            time_reference=time_reference,
            fallback_layer=1,
            reason="Layer 3 is not enabled, so compare Layer 2 facts chronologically.",
        )

    # Current state
    if matches_any(text, CURRENT_PATTERNS):
        return RouteDecision(
            query=text,
            query_type=QueryType.CURRENT_STATE.value,
            target_layer=2,
            layer_name="time_aware_facts_events",
            retrieval_strategy="retrieve_latest_valid_fact",
            time_reference=time_reference or "current",
            fallback_layer=1,
            reason="Question asks for the latest currently valid information.",
        )

    # Historical state
    if matches_any(text, HISTORICAL_PATTERNS) or re.search(
        r"\b(?:19|20)\d{2}\b", text
    ):
        return RouteDecision(
            query=text,
            query_type=QueryType.HISTORICAL.value,
            target_layer=2,
            layer_name="time_aware_facts_events",
            retrieval_strategy="retrieve_fact_valid_at_time",
            time_reference=time_reference,
            fallback_layer=1,
            reason="Question asks what was true at an earlier point in time.",
        )

    # Default factual query
    return RouteDecision(
        query=text,
        query_type=QueryType.GENERAL_FACT.value,
        target_layer=2,
        layer_name="time_aware_facts_events",
        retrieval_strategy="retrieve_relevant_fact",
        time_reference=time_reference,
        fallback_layer=1,
        reason="No special temporal pattern was detected, so structured facts are used.",
    )
