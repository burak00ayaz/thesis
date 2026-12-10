"""Apply fictional alias mappings using the shared span-resolution rules."""

import re


def alias_pattern(alias):
    return rf"(?<!\w){re.escape(alias)}(?!\w)"


def resolve_spans(
    spans: list[tuple[int, int, str]],
) -> list[tuple[int, int, str]]:
    """Resolve nested spans using longest-span precedence.

    - Prefer complete enclosing spans over nested spans.
    - Deduplicate identical replacements.
    - Reject conflicting replacements for identical spans.
    - Reject partially overlapping spans.
    """

    # Deduplicate identical spans and replacements.
    candidates = sorted(
        set(spans),
        key=lambda span: (span[0], -span[1]),
    )

    resolved = []

    for start, end, replacement in candidates:
        if not resolved:
            resolved.append((start, end, replacement))
            continue

        prev_start, prev_end, prev_replacement = resolved[-1]

        # No overlap.
        if start >= prev_end:
            resolved.append((start, end, replacement))
            continue

        # Identical spans with conflicting replacements.
        if start == prev_start and end == prev_end:
            if replacement != prev_replacement:
                raise ValueError(
                    f"Conflicting replacements for span "
                    f"({start}, {end}): "
                    f"{prev_replacement!r} vs {replacement!r}"
                )
            continue

        # Fully nested span: keep the enclosing replacement.
        if start >= prev_start and end <= prev_end:
            continue

        # Partial overlap: cannot safely resolve.
        raise ValueError(
            f"Partially overlapping replacement spans: "
            f"({prev_start}, {prev_end}) and ({start}, {end})"
        )

    return resolved


def find_replacement_spans(text, mappings):
    spans = []
    for mapping in mappings:
        for alias, replacement in mapping["alias_replacements"].items():
            spans.extend((*match.span(), replacement) for match in re.finditer(alias_pattern(alias), text))
    return resolve_spans(spans)


def apply_spans(text, spans):
    parts = []
    cursor = 0
    for start, end, replacement in spans:
        parts.extend((text[cursor:start], replacement))
        cursor = end
    parts.append(text[cursor:])
    return "".join(parts)


def substitute_context(context, mappings):
    return apply_spans(context, find_replacement_spans(context, mappings))


def substitute_triplet(original, mappings):
    """Apply one alias inventory independently to each original QA field."""
    return {
        "context": substitute_context(original["context"], mappings),
        "question": substitute_context(original["question"], mappings),
        "answers": [substitute_context(answer, mappings) for answer in original["answers"]],
    }


def build_arms(original, mappings):
    """Apply all mappings in one arm and the gold-answer entities in the other."""
    answer_surfaces = set()
    answers = []
    for answer in original["answers"]:
        spans = find_replacement_spans(answer, mappings)
        answers.append(apply_spans(answer, spans))
        answer_surfaces.update(answer[start:end] for start, end, _ in spans)

    answer_aliases = {
        alias
        for mapping in mappings
        if answer_surfaces.intersection(mapping["alias_replacements"])
        for alias in mapping["alias_replacements"]
    }
    fictional_all = {"answers": answers}
    fictional_answer = {"answers": answers}
    for field in ("context", "question"):
        text = original[field]
        spans = find_replacement_spans(text, mappings)
        fictional_all[field] = apply_spans(text, spans)
        fictional_answer[field] = apply_spans(
            text, (span for span in spans if text[span[0]:span[1]] in answer_aliases),
        )
    return {"fictional_all": fictional_all, "fictional_answer": fictional_answer}
