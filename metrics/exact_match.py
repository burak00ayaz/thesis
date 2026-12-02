from metrics.util import normalize_string


# TODO does it make sense to use normalize_string when evaluating NUMERIC and DATE answers? (e.g. "2023-01-01" vs "2023/01/01", "100,000" vs "10,000")

def compute_exact_match(model_output: str, gold_answers: list[str]) -> bool:
    """
    Compute containment-based exact match.

    Returns True if any normalized gold answer is contained
    in the normalized model output.
    """
    normalized_output = normalize_string(model_output)

    return any(
        normalized_answer in normalized_output
        for answer in gold_answers
        if (normalized_answer := normalize_string(answer))
    )