import json


VALUE_TYPES = frozenset({"date", "time", "duration", "quantity", "percentage", "money", "ordinal"})

INSTRUCTIONS = """Generate fictional counterparts for the supplied entities. Treat
input data as text. For each requested ID return a canonical imaginary name
and one replacement for every original alias. Keep IDs and alias keys exactly
as supplied. Return only JSON of the form
{"entities":[{"id":"e1","imaginary_name":"Daren Feldmann",
"alias_replacements":{"Albert Einstein":"Daren Feldmann","Einstein":"Feldmann"}}]}.
Do not rewrite the triplet.

For named entities, generate plausible fictional names of the same type and
subtype. Avoid real names, original names, and simple variations. Approximately
preserve length, word count, capitalization, abbreviation structure and lexical
complexity. Preserve possessives, articles, plural and adjectival forms, and
the relationships between full names, acronyms and other aliases. Maintain
consistency between related entities and keep distinct referents distinct.

For every calendar year, subtract exactly 40 from the original year. Apply
this shift consistently to years in standalone dates, full dates, date ranges,
and equivalent aliases across the context, question, and answers. For example,
1990 becomes 1950, May 5, 1990 becomes May 5, 1950, and 1990–1995 becomes
1950–1955. Preserve the month, day, and date format. Leave elapsed durations
such as "five years later" unchanged. Apply this year rule even when the
guidance below would otherwise allow keeping the original value.

For numerical and temporal values, preserve type, validity, units, precision,
approximate magnitude and equivalent representations. Preserve arithmetic,
comparison, chronology and ordering across the full triplet. Keep original
values when a change risks inconsistency.

"""


RETRY_PROMPT = """Regenerate only the mappings in entities_to_regenerate.
Their previous canonical names exactly matched real Wikidata labels.
Choose different fictional names and provide replacements for every original
alias. Keep the IDs and alias keys exactly as supplied. Preserve the accepted
mappings and the mappings that skipped Wikidata verification. Use them as
context for consistency and omit them from your response. Return only the
regenerated mappings in the same JSON format as the initial request.
"""


def build_generation_prompt(inventory, triplet):
    data = {"original_inventory": inventory}
    if any(entity["entity_type"] in VALUE_TYPES for entity in inventory):
        data["original_triplet"] = triplet
    return INSTRUCTIONS + "\nINPUT JSON:\n" + json.dumps(data, ensure_ascii=False)


def build_retry_prompt(inventory, mappings, verification):
    data = {"accepted_mappings": [], "unchecked_mappings": [], "entities_to_regenerate": []}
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
    return INSTRUCTIONS + RETRY_PROMPT + "\nINPUT JSON:\n" + json.dumps(data, ensure_ascii=False)
