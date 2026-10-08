"""Entity schema for the temporal graph memory agent (DS492, Project 4).

GRANULARITY RULE (derived from conv-26: 19 sessions, 199 questions)
-------------------------------------------------------------------
A mention gets its OWN NODE when it is named or uniquely identifiable AND at
least one of these holds:
  1. it appears in 2+ sessions, or must be linked across sessions
     (e.g. "my home country" in D3:13 is only named "Sweden" in D4:3);
  2. a question asks an attribute of it (what / why / who / how many), e.g. the
     adoption agency (mentioned in sessions 2, 13, 17, 19; asked "why did
     Caroline choose it?", "who does it support?");
  3. it is the answer to a "where / who" question (Sweden, the pets).
Otherwise it is stored as a PROPERTY on the Event it belongs to (location_note),
e.g. the school where Caroline gave her speech, the cafe, the park.

Ongoing states ("single", "transgender woman", "lives in X") are NOT fields.
They belong in time-stamped facts (edges with valid periods), because fields are
overwritten while facts are closed out and kept.

KNOWN GAPS (found in conv-26, decide before ingesting everything)
-----------------------------------------------------------------
Books, artworks, objects, music and hobbies are asked about a lot ("What books
has Melanie read?", "What has Melanie painted?", "What items has Melanie
bought?"). Pets too (Oliver, Luna, Bailey, Oscar). None fit the five types, so
Graphiti will keep them as untyped entities. Consider one extra type later.

TEST FIRST (before scaling up)
------------------------------
1. Plan/outcome merge risk: ingest conv-26 sessions 1-4 and check whether the
   May plan (D2:7) and the June trip (D4:8) are two Event nodes or one. If they
   merge, OutcomeOf never fires; fall back to recording the plan as a dated
   fact (edge) and drop status from the node.
2. Pass each session's timestamp to add_episode as a timezone-aware UTC
   reference_time, or "last Friday" resolves against ingestion time.
3. Put rules that apply to every entity in custom_extraction_instructions; this
   module docstring never reaches the LLM (only class docstrings and field
   descriptions do).

Reserved EntityNode attribute names (do not use as fields): uuid, name,
group_id, labels, created_at, name_embedding, summary, attributes.
"""

from typing import Literal, Optional

from pydantic import BaseModel, Field


class Person(BaseModel):
    """One of the two speakers in the conversation (the central persona), such
    as Caroline or Melanie. Not for people they merely mention; use
    RelatedPerson for those. Ongoing states about the speaker are stored as
    facts, not as fields here."""


class RelatedPerson(BaseModel):
    """A person a speaker mentions who is not a speaker: family, partner,
    friend, mentor, child. Create a node when the person is named or counted or
    appears in more than one session ("my husband", "my daughter", "my
    grandma")."""

    relationship: Optional[str] = Field(
        None, description="Relationship to the speaker, e.g. husband, daughter, grandmother, friend, mentor."
    )
    related_to: Optional[str] = Field(
        None, description="Name of the speaker this person is related to, e.g. Melanie."
    )


class Event(BaseModel):
    """Something that happened, is happening, or is planned for a specific time:
    a trip, workshop, race, meeting, speech, job change, move, breakup, or
    milestone. A plan such as "we're thinking about going camping next month"
    is an Event with status planned, not a completed fact. A later report of the
    same plan happening is a separate Event with status occurred. One-off minor
    places (a school, cafe or park mentioned once) go in location_note; a place
    that recurs across sessions gets its own Place node."""

    status: Optional[Literal["planned", "occurred", "cancelled"]] = Field(
        None, description="planned for intentions and future plans; occurred once it happened; cancelled if it fell through."
    )
    date_wording: Optional[str] = Field(
        None, description="The time phrase as spoken, e.g. 'next month', 'last Friday', 'two days ago'."
    )
    date_resolved: Optional[str] = Field(
        None, description="Absolute date or date range (YYYY-MM-DD) worked out from the session date, if possible."
    )
    location_note: Optional[str] = Field(
        None, description="Minor place where it happened (a school, cafe, park) when that place is not a separate Place node."
    )


class Place(BaseModel):
    """A named or recurring location that matters across the conversation, such
    as a country (home country), a landmark (Grand Canyon), or a recurring
    kind of site people keep returning to (the beach). A one-off background
    location belongs in Event.location_note instead."""

    place_kind: Optional[str] = Field(
        None, description="Kind of place, e.g. country, landmark, beach, park."
    )


class Organization(BaseModel):
    """A group, institution, or program a speaker interacts with: an adoption
    agency, school, youth center, church, mentorship program, or activist
    group. Create a node when it is mentioned in several sessions or someone
    asks about its attributes (who it supports, why it was chosen)."""

    org_kind: Optional[str] = Field(
        None, description="Kind of organization, e.g. adoption agency, school, youth center, program."
    )


class OutcomeOf(BaseModel):
    """Links a later Event to the earlier planned Event it fulfilled, cancelled,
    or partly fulfilled (example: the June camping trip as the outcome of the
    May plan to go camping next month)."""

    outcome_note: Optional[str] = Field(
        None, description="Short note on how the plan ended: happened, fell through, partly happened."
    )


ENTITY_TYPES = {
    "Person": Person,
    "RelatedPerson": RelatedPerson,
    "Event": Event,
    "Place": Place,
    "Organization": Organization,
}

EDGE_TYPES = {"OutcomeOf": OutcomeOf}
EDGE_TYPE_MAP = {("Event", "Event"): ["OutcomeOf"]}

_RESERVED = {"uuid", "name", "group_id", "labels", "created_at", "name_embedding", "summary", "attributes"}

if __name__ == "__main__":
    for label, cls in {**ENTITY_TYPES, **EDGE_TYPES}.items():
        clash = _RESERVED & set(cls.model_fields)
        assert not clash, f"{label} uses reserved field names: {clash}"
        print(label, "ok, fields:", list(cls.model_fields))