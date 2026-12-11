
import json

from open_router.api import create_decision


STANDALONE_QUESTIONS = {
    "question_is_clear": {
        "type": "noul",
        "instructions": (
            "Does the question clearly specify what is being asked "
            "in the supplied context? Evaluate clarity independently "
            "of whether the question is answerable. Unfamiliar or "
            "fictional entity names do not make a question unclear."
        ),
    },
    "answers_are_supported_by_context": {
        "type": "noul",
        "instructions": (
            "Does the supplied context support every supplied answer "
            "as a valid response to the question? Use only the "
            "information in the context. Treat fictional entities "
            "and counterfactual facts as valid within the context. "
            "Equivalent answer representations, such as '7' and "
            "'seven', are acceptable. If the answer list is empty, "
            "answer yes only if the question is unanswerable from "
            "the context."
        ),
    },
    "supplied_answers_are_clear": {
        "type": "noul",
        "instructions": (
            "Is every supplied answer a clear and appropriately "
            "specific response to what the question asks? Short "
            "extractive answers, including single entity names and "
            "numerical values, are acceptable. Duplicate answers "
            "and equivalent surface forms are acceptable. Do not "
            "penalize unfamiliar or fictional names. Evaluate "
            "answer clarity independently of factual correctness. "
            "If the answer list is empty, answer yes only if the "
            "question is unanswerable."
        ),
    },
}


MAPPING_QUESTIONS = {
    "all_eligible_entities_are_mapped": {
        "type": "noul",
        "instructions": (
            "Check the original context, question, and every answer "
            "for eligible named entities and explicit numerical or "
            "temporal values missing from the mapping. Include full "
            "names, shortened names, abbreviations, possessive and "
            "adjectival forms, and equivalent value representations. "
            "Do not count ordinary descriptive phrases, technical "
            "terminology, pronouns, or grammatical markers as "
            "separate entities. A mention covered by a complete "
            "enclosing entity replacement does not require a separate "
            "mapping. Explicit identity mappings for numerical and "
            "temporal values are allowed. Evaluate coverage only, "
            "not the correctness of the proposed replacements."
        ),
    },
    "entities_are_consistently_replaced": {
        "type": "noul",
        "instructions": (
            "Check whether mapped mentions referring to the same "
            "original entity refer to the same fictional counterpart, "
            "and whether distinct original referents remain distinct. "
            "Use alias_replacements and occurrence selectors. "
            "Different surface forms of the same fictional entity "
            "are allowed. Complete enclosing entity mentions take "
            "precedence over nested mentions. Do not require every "
            "replacement to equal fictional_name. Evaluate the "
            "consistency of mapped entities independently of whether "
            "all eligible entities were identified. Ignore unrelated "
            "metadata defects that do not affect entity resolution "
            "or the substituted text."
        ),
    },
    "entity_types_are_preserved": {
        "type": "noul",
        "instructions": (
            "Check whether each substituted mention preserves the "
            "semantic type and subtype of the original referent. "
            "People must remain people, cities must remain cities, "
            "organizations must remain organizations, numbers must "
            "remain valid numbers, and dates must remain valid dates. "
            "Infer the entity's type from its role in the context, "
            "not solely from the appearance of its fictional name "
            "or the declared entity_type field. Unfamiliar names, "
            "missing mappings, and changed numerical values are not "
            "in themselves type violations. Answer no only when "
            "a substitution changes the semantic type or subtype."
        ),
    },
    "context_relationships_are_preserved": {
        "type": "noul",
        "instructions": (
            "Compare the original and imaginary contexts after "
            "accounting for the declared entity and value "
            "substitutions. Check whether any expressed relationship, "
            "attribution, negation, qualifier, comparison, or causal "
            "dependency has changed, including information unrelated "
            "to the question. Do not penalize changed entity identities "
            "or numerical values themselves when their relevant "
            "relationships are preserved. Do not penalize incomplete "
            "entity coverage or metadata defects unless they actually "
            "alter a contextual relationship. Treat both contexts "
            "as self-contained and do not rely on external knowledge. "
            "Answer no only if a concrete contextual relationship "
            "has been altered."
        ),
    },
    "numerical_and_temporal_relationships_are_preserved": {
        "type": "noul",
        "instructions": (
            "Check whether numerical and temporal substitutions "
            "introduce contradictions or alter arithmetic, equality, "
            "inequality, comparison, ordering, ranking, chronology, "
            "duration, or measurement relationships expressed or "
            "necessarily implied by the original example. Different "
            "numerical values and dates are allowed. Do not require "
            "the original values themselves to remain unchanged. "
            "Do not infer dependencies unsupported by the text or "
            "rely on external factual knowledge. Answer yes if no "
            "relevant numerical or temporal relationship is broken, "
            "including when there are no such relationships."
        ),
    },
    "question_and_answer_relationship_is_preserved": {
        "type": "noul",
        "instructions": (
            "After accounting for the declared substitutions, does "
            "the imaginary question ask for the same relationship "
            "as the original question, using corresponding supporting "
            "evidence and the same reasoning operations? Check that "
            "answerability and the semantic correspondence of every "
            "answer are preserved. Changes in entity identities "
            "and numerical answer values are allowed when they "
            "follow the mapping. Do not penalize unfamiliar names "
            "or changes in difficulty caused solely by reduced "
            "entity familiarity. Ignore defects unrelated to the "
            "question unless they affect its answerability or "
            "reasoning requirements. Evaluate preservation relative "
            "to the original example, rather than requiring the "
            "original example itself to be flawless."
        ),
    },
}


def prepare_entities_for_verification(
    entities: list[dict],
) -> list[dict]:
    """Retain only metadata needed for semantic mapping verification."""

    return [
        {
            "id": entity["id"],
            "original_aliases": entity["original_aliases"],
            "fictional_name": entity["fictional_name"],
            "alias_replacements": entity["alias_replacements"],
            "entity_type": entity["entity_type"],
            "occurrences": entity["occurrences"],
        }
        for entity in entities
    ]


def verify_standalone(imaginary: dict) -> dict:
    """Verify the synthetic QA triplet independently."""

    return create_decision(
        state=json.dumps(
            imaginary,
            ensure_ascii=False,
        ),
        questions=STANDALONE_QUESTIONS,
    )


def verify_relationships(
    original: dict,
    imaginary: dict,
    entities: list[dict],
) -> dict:
    """Verify entity mappings and semantic preservation."""

    verification_entities = prepare_entities_for_verification(
        entities
    )

    return create_decision(
        state=json.dumps(
            {
                "original": original,
                "imaginary": imaginary,
                "entities": verification_entities,
            },
            ensure_ascii=False,
        ),
        questions=MAPPING_QUESTIONS,
    )


def verify_mapping(
    original: dict,
    imaginary: dict,
    entities: list[dict],
) -> dict:
    """Verify a deterministically generated synthetic QA triplet."""

    standalone = verify_standalone(imaginary)

    mapping = verify_relationships(
        original=original,
        imaginary=imaginary,
        entities=entities,
    )

    return {
        "standalone": standalone,
        "mapping": mapping,
    }
