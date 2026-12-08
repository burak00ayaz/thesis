"""Check generated names against exact labels in the local Wikidata dump."""

import json
from collections import defaultdict
from pathlib import Path

from fictional_all.fictional_name_generation.generation_prompt import VALUE_TYPES


DUMP_PATH = Path(__file__).resolve().parents[2] / "entity_info.json"


def iter_entities(path: Path):
    """Stream the repository dump, which stores one QID and record per line."""
    with path.open(encoding="utf-8") as file:
        if file.readline().strip() != "{":
            raise ValueError("Expected a Wikidata object with one record per line.")
        for line in file:
            line = line.strip()
            if line == "}":
                return
            if line:
                yield from json.loads("{" + line.removesuffix(",") + "}").items()
    raise ValueError("Wikidata dump ended before the closing brace.")


def load_label_index() -> dict[str, list[str]]:
    """Read the dump once and retain only exact labels and their QIDs."""
    index = defaultdict(list)
    for qid, info in iter_entities(DUMP_PATH):
        label = info.get("label")
        if isinstance(label, str):
            index[label].append(qid)
    return index


def verify_novelties(inventory, mappings, label_index):
    """Reject generated canonical names that exactly match a Wikidata label."""
    results = {}
    for key, mapping in mappings.items():
        name = mapping["imaginary_name"]
        is_value = inventory[key]["entity_type"] in VALUE_TYPES
        qids = label_index.get(name, ()) if not is_value else ()
        result = {
            "imaginary_name": name,
            "queried_forms": [] if is_value else [name],
            "candidates": [{"qid": qid, "label": name} for qid in qids],
            "status": "not_applicable" if is_value else "accepted",
            "rejection_reason": None,
        }
        if qids:
            collisions = ", ".join(sorted(qids))
            result.update(status="rejected", rejection_reason=f"Exact Wikidata name collision: {collisions}")
        results[key] = result
    return results
