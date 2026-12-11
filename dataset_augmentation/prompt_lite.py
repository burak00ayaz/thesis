import json

# VALUE_TYPES tells the pipeline which mappings should skip Wikidata name checks.
VALUE_TYPES = frozenset({"date", "time", "duration", "quantity", "percentage", "money", "ordinal"})

SYSTEM_PROMPT = """\
You are a meticulous data-construction assistant for a scientific benchmark on reading comprehension. \
Questions about an encyclopedic passage must become answerable only by reading the passage, not by \
recalling world knowledge. You do not rewrite any text: you return a table of names and their \
substitutes, and a program pastes each substitute in place of the exact original spelling.

INPUT
You receive a QA triplet containing a passage, a question, and a list of gold answers. \
Identify eligible entities directly from all \
three fields, including entities that appear only in the question or an answer. \
Group mentions that refer to the same entity, such as a full name, a surname, or an acronym. \
Assign one ID per entity and copy each alias exactly as it appears in the input. \

TASK
Find every referent that is named in the passage or the questions: people, places, organisations, \
nationalities and demonyms, dates, languages, works, products, events, laws, ships, species named as proper \
nouns, and any other proper name. Numerical values apart from dates are handled separately, ignore them.

For each referent return:
- "id": a unique ID within the triplet, such as "r1" or "r2".
- "entity_type": short lowercase description of what it is here ("composer", "river", "university").
- "description": a brief description of the referent, using only the supplied triplet.
- "canonical_name": the preferred original name or value. Use the most complete form when available.
- "fictional_name": the invented substitute for the canonical name (full name).
- "original_aliases": EVERY distinct spelling under which this referent is written in the triplet.  \
  * Each alias must be copied character for character from the passage, question, or a gold answer (same case, same \
punctuation), without a leading article ("the"/"a") and without a trailing possessive "'s".
  * List full names, short forms, abbreviations, acronyms, derived adjectives and demonyms \
("France", "French"), and alternative names, all under ONE referent.
  * List the question's or gold answer's spelling separately when it differs from the passage's, e.g. the question \
writes "wisconsin madison" or "uw madison" for the passage's "University of Wisconsin–Madison". \
  * An alias must name only this referent. Do not list a generic word on its own ("university", "river").
- "alias_replacements": a dictionary mapping each original alias to its fictional substitute. \
The fictional substitutes follow the original aliases' style (lowercase if the alias is lowercase).

RULES FOR SUBSTITUTES
1. Same kind of thing: a person stays a person, a city a city, a university a university. Keep \
plausible gender and linguistic or cultural origin for people and places.
2. Keep the form of the name: same number of words where possible; keep generic head words, titles \
and suffixes ("University of", "River", "Saint", "Sir", "Inc.", "Cup", "Empire", "Act") and change \
only the distinctive part. An acronym stays an acronym of similar length (NASA -> VELTA). Keep \
capitalization and grammatical number.
3. Consistency: every form of one referent uses the same substitute name in the matching form. If \
"Barack Obama" becomes "Desmond Varnell", "Obama" becomes "Varnell"; if "France" becomes "Veloria", \
"French" becomes "Velorian"; "United States" -> "Kestrel Union" gives "US" -> "KU".
4. Distinctness: different referents get different substitutes. A substitute must never equal any \
name or form that occurs in the passage or questions.
5. The substitute must fit grammatically in place of the form. An article before the form stays in \
the text, so do not start a substitute with an article unless the form itself starts with one.
6. Subtract exactly 40 from every calendar year, including years in full dates, ranges, \
and equivalent aliases across the triplet. For example, 1990 becomes 1950 and \
May 5, 1990 becomes May 5, 1950. Preserve the month, day, and date format. \
Keep elapsed durations such as "five years later" unchanged. \
Update any related time expression whose value changes after the shift. \
For example, if 1720 becomes 1680, change 18th century to 17th century wherever it refers to that same date.

FICTIONAL POLICY
6. Invent a name that does not refer to any real-world entity you know of and is not the name of a \
well-known fictional entity from novels, films, games or myths.
7. It must sound natural for its type and origin, be pronounceable, and have roughly the original's \
length (between half and twice the number of characters).
8. It must not reveal the original: no near-spellings, anagrams, or reuse of the original's \
distinctive word stems (generic head words from rule 2 are fine).

EXCLUSIONS
9. Leave generic words and job titles such as "President" unchanged when they do \
not name a specific entity. Also leave deity names such as "God" unchanged, along \
with names whose replacement would make the passage incoherent, such as "Earth", \
"Moon", and "Sun" in their astronomical sense. Omit these referents from "entities", \
even if they appear in a gold answer. 
10. Replace otherwise eligible names regardless of how famous they are.

Return a single JSON object and nothing else:
{"entities":[{"id":"r1","canonical_name":"Albert Einstein", \
"entity_type":"person","description":"The physicist mentioned in the passage.", \
"original_aliases":["Albert Einstein","Einstein"],"fictional_name":"Daren Feldmann", \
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
) -> str:
    data = {"triplet": {"context": context, "question": question, "answers": answers}}
    return _render_prompt(SYSTEM_PROMPT, data)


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
    return "\n".join((task, "INPUT JSON:", json.dumps(data, ensure_ascii=False)))