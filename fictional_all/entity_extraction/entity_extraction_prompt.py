
ENTITY_EXTRACTION_INSTRUCTIONS = """
Extract and resolve all eligible entities appearing in the supplied
context, question, and reference answers.

The extracted entities will later be replaced with fictional
counterparts. Your task is only to identify and describe the
original entities and their surface forms.

1. ENTITY EXTRACTION

- Identify all entities belonging to the supported entity types,
  including entities unrelated to the question.
- Examine the entire context, question, and every reference answer.
- Pay particular attention to entities constituting the answers.
- Do not extract ordinary nouns, generic descriptions, pronouns,
  or technical terminology as named entities.
- Treat complete named works, organizations, events, and titles
  as entities rather than extracting their components independently,
  unless those components also refer to entities in their own right.

2. ENTITY RESOLUTION AND ALIASES

- Group surface forms referring to the same underlying entity
  into a single entity entry.
- Keep distinct referents separate, even when they share the
  same surface form.
- Identify all surface forms of each entity, including:
  - Full and shortened names.
  - Alternative spellings.
  - Abbreviations and acronyms.
  - Possessive forms.
  - Adjectival and nationality forms.
  - Equivalent numerical and temporal representations,
    when applicable.
- Include articles when their grammatical use depends on
  the entity name.
- Preserve the exact spelling, capitalization, punctuation,
  and whitespace of every extracted surface form.
- Every original alias must occur verbatim in at least one
  of the supplied fields.
- Do not invent aliases that do not occur in the input.

3. ENTITY CLASSIFICATION

- Assign each entity the most appropriate supported entity type
  based on its meaning and role in the supplied triplet.
- Select a canonical name that best identifies the entity.
  Prefer its most complete surface form.
- Provide a short description based exclusively on information
  available in the supplied triplet.
- Do not introduce external knowledge into the description.

4. SUBSTITUTION FEASIBILITY

The entities will later be substituted using global string
replacements.

If an identical surface form refers to different entities,
or if some occurrences of a surface form require different
replacements or must remain unchanged, mark the extraction
as ambiguous.

Overlapping aliases are allowed when they can be resolved
by giving longer, enclosing aliases precedence.

5. OUTPUT

Return a JSON object containing:

- ambiguous: Whether global substitution requires ambiguous
  or occurrence-specific replacements.
- entities: The list of extracted entities.

Each entity must contain:
- id: Unique identifier within the triplet (e1, e2, ...).
- canonical_name: The preferred identifying name.
- entity_type: One of the supported entity types.
- description: A short, context-grounded description.
- original_aliases: All distinct surface forms found in the input.

Return an empty entities list if no eligible entities are found.

Do not generate fictional names, suggest replacements, or rewrite
any part of the original triplet.

Return valid JSON only.
"""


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


import json


def build_entity_extraction_prompt(
    question: str,
    context: str,
    answers: list[str],
    supported_entity_types: dict[str, str] | None = None,
) -> str:

    if supported_entity_types is None:
        supported_entity_types = SUPPORTED_ENTITY_TYPES

    triplet = {
        "context": context,
        "question": question,
        "answers": answers,
    }

    return (
        ENTITY_EXTRACTION_INSTRUCTIONS.strip()
        + "\n\nSUPPORTED ENTITY TYPES:\n"
        + json.dumps(
            supported_entity_types,
            ensure_ascii=False,
            indent=2,
        )
        + "\n\nINPUT TRIPLET:\n"
        + json.dumps(
            triplet,
            ensure_ascii=False,
            indent=2,
        )
    )

