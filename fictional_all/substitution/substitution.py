"""Apply fictional alias mappings using the shared span-resolution rules."""

import re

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


def substitute_context(context, mappings):
    spans = []
    for mapping in mappings:
        for alias, replacement in mapping["alias_replacements"].items():
            pattern = rf"(?<!\w){re.escape(alias)}(?!\w)"
            spans.extend((*match.span(), replacement) for match in re.finditer(pattern, context))
    parts = []
    cursor = 0
    for start, end, replacement in resolve_spans(spans):
        parts.extend((context[cursor:start], replacement))
        cursor = end
    parts.append(context[cursor:])
    return "".join(parts)


def substitute_triplet(original, mappings):
    """Apply one alias inventory independently to each original QA field."""
    return {
        "context": substitute_context(original["context"], mappings),
        "question": substitute_context(original["question"], mappings),
        "answers": [substitute_context(answer, mappings) for answer in original["answers"]],
    }
