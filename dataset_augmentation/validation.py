import json
import re
from collections import defaultdict

from dataset_augmentation.prompts import SUPPORTED_ENTITY_TYPES
from dataset_augmentation.substitution import alias_pattern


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


def validate_extraction(
    payload: object,
    context: str,
    question: str,
    answers: list[str],
    *,
    require_mappings: bool = False,
) -> None:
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
        if any(not isinstance(alias, str) or not alias.strip() for alias in aliases):
            raise ValueError(f"Entity {entity_id!r} has an invalid alias.")
        if require_mappings:
            validate_mapping(entity, aliases)
            normalized_replacements = {}

        for alias_index, alias in enumerate(aliases):
            spelling = resolve_alias(alias, entity_id, fields, require_mappings)
            aliases[alias_index] = spelling
            if require_mappings:
                replacement = entity["alias_replacements"][alias]
                if normalized_replacements.setdefault(spelling, replacement) != replacement:
                    raise ValueError(f"Alias {spelling!r} for {entity_id!r} has conflicting replacements.")
        if require_mappings:
            entity["original_aliases"] = list(normalized_replacements)
            entity["alias_replacements"] = normalized_replacements

    conflicts = find_ambiguous_aliases(entities)
    if conflicts:
        raise ValueError(f"Aliases assigned to multiple entities: {conflicts!r}.")
    if payload["ambiguous"]:
        raise ValueError("The model marked the extraction as ambiguous.")


def resolve_alias(alias, entity_id, fields, require_mappings):
    flexible_whitespace = r"\s+".join(re.escape(part) for part in alias.split())
    if require_mappings:
        # Use the same boundaries as substitution so an accepted alias can be replaced.
        if any(re.search(alias_pattern(alias), field) for field in fields):
            return alias
        pattern = re.compile(rf"(?<!\w){flexible_whitespace}(?!\w)", re.IGNORECASE)
    else:
        if any(alias.lower() in field.lower() for field in fields):
            return alias
        pattern = re.compile(flexible_whitespace)

    spellings = {match.group() for field in fields for match in pattern.finditer(field)}
    if not spellings:
        raise ValueError(f"Alias {alias!r} for {entity_id!r} is absent from the source.")
    if len(spellings) > 1:
        raise ValueError(
            f"Alias {alias!r} for {entity_id!r} matches multiple source spellings: "
            f"{sorted(spellings)!r}."
        )
    return spellings.pop()


def validate_mapping(mapping, aliases):
    entity_id = mapping["id"]
    name = mapping.get("imaginary_name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"Expected a nonempty imaginary name for {entity_id}.")
    replacements = mapping.get("alias_replacements")
    if not isinstance(replacements, dict) or replacements.keys() != set(aliases) or not all(
        isinstance(value, str) and value.strip() for value in replacements.values()
    ):
        raise ValueError(f"Expected a replacement for every original alias of {entity_id}.")


def parse_mappings(response, expected_entities):
    payload = json.loads(response)
    if not isinstance(payload, dict) or not isinstance(payload.get("entities"), list):
        raise ValueError("Expected an entities list in the generation response.")
    entities = payload["entities"]
    mappings = {}
    for entity in entities:
        if not isinstance(entity, dict) or not isinstance(entity.get("id"), str):
            raise ValueError("Expected an entity object with a string ID.")
        entity_id = entity["id"]
        if entity_id in mappings or entity_id not in expected_entities:
            raise ValueError("Expected exactly one mapping for each requested entity ID.")
        validate_mapping(entity, expected_entities[entity_id]["original_aliases"])
        mappings[entity_id] = {
            "id": entity_id,
            "imaginary_name": entity["imaginary_name"],
            "alias_replacements": entity["alias_replacements"],
        }
    if mappings.keys() != expected_entities.keys():
        raise ValueError("Expected exactly one mapping for each requested entity ID.")
    return mappings
