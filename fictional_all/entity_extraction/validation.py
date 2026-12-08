import re
from collections import defaultdict

from fictional_all.entity_extraction.entity_extraction_prompt import SUPPORTED_ENTITY_TYPES


def find_ambiguous_aliases(entities: list[dict]) -> dict[str, list[str]]:
    """
    Detect aliases that are assigned to multiple distinct entities.
    For example, if two entities share an alias, the alias is ambiguous.

    Since the substitution pipeline uses global string replacements
    without occurrence selectors, a single alias must not refer to
    multiple entities within the same QA triplet.

    Returns a dictionary mapping each conflicting alias to the list
    of entity IDs associated with it. An empty dictionary indicates
    that no conflicting aliases were detected.

    This check is case-sensitive and does not detect semantic
    ambiguities or incorrectly grouped entities.
    """
    alias_to_entities = defaultdict(set)

    for entity in entities:
        entity_id = entity["id"]

        for alias in entity["original_aliases"]:
            alias_to_entities[alias].add(entity_id)

    ambiguous_aliases = {
        alias: sorted(entity_ids)
        for alias, entity_ids in alias_to_entities.items()
        if len(entity_ids) > 1
    }

    return ambiguous_aliases


def validate_extraction(payload: object, context: str, question: str, answers: list[str]) -> None:
    """Resolve alias whitespace to the source spelling and validate the extraction."""
    if not isinstance(payload, dict) or type(payload.get("ambiguous")) is not bool:
        raise ValueError("Expected an object with a boolean ambiguous field.")
    entities = payload.get("entities")
    if not isinstance(entities, list):
        raise ValueError("Expected an entities list.")

    fields = (context, question, *answers)
    entity_ids = set()
    for index, entity in enumerate(entities, start=1):
        if not isinstance(entity, dict):
            raise ValueError(f"Entity {index} must be an object.")
        for field in ("id", "canonical_name", "entity_type", "description"):
            value = entity.get(field)
            if not isinstance(value, str) or (field != "description" and not value.strip()):
                raise ValueError(f"Entity {index} has an invalid or missing {field}.")
        entity_id = entity["id"]
        if entity_id in entity_ids:
            raise ValueError(f"Duplicate entity ID {entity_id!r}.")
        entity_ids.add(entity_id)
        if entity["entity_type"] not in SUPPORTED_ENTITY_TYPES:
            raise ValueError(f"Entity {entity_id!r} has unsupported type {entity['entity_type']!r}.")
        aliases = entity.get("original_aliases")
        if not isinstance(aliases, list) or not aliases:
            raise ValueError(f"Entity {entity_id!r} needs a nonempty original_aliases list.")
        for alias_index, alias in enumerate(aliases):
            if not isinstance(alias, str) or not alias.strip():
                raise ValueError(f"Entity {entity_id!r} has an invalid alias.")
            if any(alias.lower() in field.lower() for field in fields):
                continue

            pattern = re.compile(r"\s+".join(re.escape(part) for part in alias.split()))
            spellings = {match.group() for field in fields for match in pattern.finditer(field)}
            if not spellings:
                raise ValueError(f"Alias {alias!r} for {entity_id!r} is absent from the source.")
            if len(spellings) > 1:
                raise ValueError(
                    f"Alias {alias!r} for {entity_id!r} matches multiple source spellings: "
                    f"{sorted(spellings)!r}."
                )
            aliases[alias_index] = spellings.pop()

    conflicts = find_ambiguous_aliases(entities)
    if conflicts:
        raise ValueError(f"Aliases assigned to multiple entities: {conflicts!r}.")
    if payload["ambiguous"]:
        raise ValueError("The model marked the extraction as ambiguous.")
