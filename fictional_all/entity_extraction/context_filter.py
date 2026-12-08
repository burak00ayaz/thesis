"""Filter contexts by token count."""

from functools import cache

from transformers import AutoTokenizer, PreTrainedTokenizerBase


@cache
def _context_tokenizer() -> PreTrainedTokenizerBase:
    return AutoTokenizer.from_pretrained("mistralai/Mistral-7B-Instruct-v0.2")


def context_token_count(context: str) -> int:
    """Count the tokens in the full context."""
    return len(
        _context_tokenizer().encode(context, add_special_tokens=False, truncation=False)
    )


def has_short_context(context: str, max_tokens: int = 128) -> bool:
    """Return whether the full context fits within the token limit."""
    return context_token_count(context) <= max_tokens
