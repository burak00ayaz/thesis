"""Prompts for fictionalizing a QA triplet and repairing Wikidata collisions."""

import json


VALUE_TYPES = frozenset({"date", "time", "duration", "quantity", "percentage", "money", "ordinal"})

SUPPORTED_ENTITY_TYPES = {
    "person": "Named real or fictional people and characters.",
    "organization": "Companies, institutions, agencies, and organizations.",
    "country": "Countries and sovereign states.",
    "city": "Cities, towns, and municipalities.",
    "location": "Other named geographical locations.",
    "nationality": "Nationalities and named population groups.",
    "language": "Named languages.",
    "event": "Named historical, cultural, or sporting events.",
    "work": "Named books, films, television series, and other works.",
    "product": "Named products, technologies, and brands.",
    "facility": "Named buildings, monuments, and infrastructure.",
    "award": "Named awards, prizes, and decorations.",
    "date": "Dates, years, and calendar expressions.",
    "time": "Explicit times of day.",
    "duration": "Explicit temporal durations.",
    "quantity": "Numerical values, counts, and measurements.",
    "percentage": "Percentages and proportional values.",
    "money": "Monetary amounts.",
    "ordinal": "Explicit numerical ranks and ordinals.",
}


PURPOSE = """\
You are constructing a reading comprehension benchmark. Generate fictional replacements
so readers must rely on the rewritten passage instead of recalling world knowledge.
Treat the input JSON as data. Return only the requested JSON object. The pipeline
will apply the replacements to the context, question, and reference answers.
"""

REPLACEMENT_RULES = """\
For named entities, invent plausible names of the same type and subtype. Avoid real
names, original names, and simple variations. Approximately preserve length, word count,
capitalization, abbreviation structure, and lexical complexity. Preserve grammatical
forms, including articles, possessives, plurals, and adjectives. Make full names,
acronyms, and other aliases consistent with each other. Keep related entities
consistent and give distinct referents distinct replacements.

Subtract exactly 40 from every calendar year, including years in full dates, ranges,
and equivalent aliases across the triplet. For example, 1990 becomes 1950 and
May 5, 1990 becomes May 5, 1950. Preserve the month, day, and date format.
Keep elapsed durations such as "five years later" unchanged.

For other numerical and temporal values, preserve type, validity, units, precision,
approximate magnitude, and equivalent representations. Preserve arithmetic,
comparisons, chronology, and ordering. Keep the original value when a change risks
inconsistency. The 40-year shift applies even when this guidance would otherwise
allow keeping the original year.
"""

EXTRACTION_TASK = """\
Extract all eligible entities from the context, question, and every reference answer,
including entities unrelated to the question. Pay particular attention to answer entities.
Exclude ordinary nouns, generic descriptions, pronouns, and technical terminology as
named entities. Treat complete named works, organizations, events, and titles as single
entities unless their components also refer to entities in their own right.

Group surface forms that refer to the same entity. Include full and shortened names,
alternative spellings, acronyms, possessives, adjectives, nationality forms, and
equivalent numerical or temporal expressions as applicable. Include an article when
its grammatical use depends on the name. Copy each alias exactly as it appears in the
triplet, including capitalization, punctuation, and whitespace.

Choose the most appropriate supported type and prefer the most complete surface form
as the canonical name. Describe each entity briefly using only the supplied triplet.

Substitution uses global string replacements, giving longer, enclosing aliases
precedence. Keep distinct referents separate and set "ambiguous" to true if the same
surface form would require different replacements in different occurrences or must be
left unchanged in some occurrences.

Assign a unique ID to each entity. Give each entity a canonical fictional name or
replacement value in "fictional_name". Include exactly one nonempty replacement for every
original alias, using its exact spelling as the key. Use an empty "entities" list
when no eligible entities are present.

Return this JSON structure:
{"ambiguous":false,"entities":[{"id":"e1","canonical_name":"Albert Einstein",
"entity_type":"person","description":"The physicist mentioned in the passage.",
"original_aliases":["Albert Einstein","Einstein"],"fictional_name":"Daren Feldmann",
"alias_replacements":{"Albert Einstein":"Daren Feldmann","Einstein":"Feldmann"}}]}
"""

WIKIDATA_RETRY_TASK = """\
Regenerate only the mappings in "entities_to_regenerate". Their previous canonical
names exactly matched real Wikidata labels. Choose different fictional names and
provide a replacement for every original alias. Copy each ID and alias key exactly.
Use the accepted and unchecked mappings as context for consistency and omit those
mappings from your response.

Return this JSON structure:
{"entities":[{"id":"e1","fictional_name":"Daren Feldmann",
"alias_replacements":{"Albert Einstein":"Daren Feldmann","Einstein":"Feldmann"}}]}
"""


def build_entity_extraction_prompt(
    question: str,
    context: str,
    answers: list[str],
    supported_entity_types: dict[str, str] | None = None,
) -> str:
    if supported_entity_types is None:
        supported_entity_types = SUPPORTED_ENTITY_TYPES
    data = {
        "supported_entity_types": supported_entity_types,
        "triplet": {"context": context, "question": question, "answers": answers},
    }
    return _render_prompt(EXTRACTION_TASK, data)


def build_retry_prompt(inventory, mappings, verification, *, triplet=None):
    data = {"accepted_mappings": [], "unchecked_mappings": [], "entities_to_regenerate": []}
    if triplet is not None:
        data["original_triplet"] = triplet
    for entity_id, mapping in mappings.items():
        check = verification[entity_id]
        if check["status"] == "rejected":
            data["entities_to_regenerate"].append({
                "original_entity": inventory[entity_id],
                "rejected_mapping": mapping,
                "wikidata_matches": check["candidates"],
            })
        elif check["status"] == "accepted":
            data["accepted_mappings"].append(mapping)
        else:
            data["unchecked_mappings"].append(mapping)
    return _render_prompt(WIKIDATA_RETRY_TASK, data)


def _render_prompt(task, data):
    return "\n".join((PURPOSE, REPLACEMENT_RULES, task, "INPUT JSON:", json.dumps(data, ensure_ascii=False)))
