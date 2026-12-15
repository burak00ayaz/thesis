"""One query-conditioned, verbatim passage span under a decoder token cap."""
import re
from itertools import batched

from lexical_side_channel.lsc import LexicalSideChannelMethod

READER = "deepset/deberta-v3-large-squad2"
REVISION = "ff971b7ff7946434a93edc8271fa4de35eab29f7"
DEFAULT_BUDGET = 14
LABEL = "\nEvidence: "


def with_span(question: str, span: str) -> str:
    return question + LABEL + span if span else question


def fit_span(text, start, end, question, tokenizer, budget):
    """Keep numeric qualifiers such as 'BC' or 'of the Common Era' if they fit."""
    span = text[start:end].strip()
    if not span:
        return ""
    if any(c.isdigit() for c in span):
        qualifier = re.match(r"\s+(?:[A-Z]{2,5}\b|of (?:the )?[A-Z]\w*(?: [A-Z]\w*)*)", text[end:])
        if qualifier:
            extended = text[start:end + qualifier.end()].strip()
            if token_cost(tokenizer, question, extended) <= budget:
                return extended
    return span if token_cost(tokenizer, question, span) <= budget else ""


def token_cost(tokenizer, question, span):
    def length(text):
        return len(tokenizer.encode(text, add_special_tokens=False))

    return length(with_span(question, span)) - length(question)


def best_span(start_logits, end_logits, sequence_ids, offsets):
    """Rank valid passage spans by start + end relative to this window's null score."""
    import torch

    positions = [i for i, sequence in enumerate(sequence_ids) if sequence == 1]
    if not positions:
        return None
    # Search a diagonal band to exclude reversed and excessively long spans.
    starts = torch.tensor(positions)
    ends = starts[:, None] + torch.arange(24)
    valid = ends <= positions[-1]
    scores = start_logits[starts, None] + end_logits[ends.clamp_max(positions[-1])]
    scores[~valid] = -torch.inf
    index = scores.argmax().item()
    i, j = divmod(index, scores.shape[1])
    score = scores[i, j] - start_logits[0] - end_logits[0]
    return score.item(), offsets[starts[i]][0], offsets[ends[i, j]][1]


class SpanLSC(LexicalSideChannelMethod):
    def __init__(self, budget=DEFAULT_BUDGET):
        import torch
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer

        if budget < 1:
            raise ValueError("budget must be positive")
        self.budget = budget
        self.decoder_tokenizer = AutoTokenizer.from_pretrained("mistralai/Mistral-7B-Instruct-v0.2")
        self.tokenizer = AutoTokenizer.from_pretrained(READER, revision=REVISION)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = AutoModelForQuestionAnswering.from_pretrained(
            READER, revision=REVISION, dtype=torch.float16 if device == "cuda" else torch.float32,
        ).to(device).eval()

    def process(self, context: list[str], question: str = "") -> str:
        return self.process_batch([context], [question])[0]

    def process_batch(self, contexts, questions):
        if any(not question.strip() for question in questions):
            raise ValueError("span_lsc requires a nonempty question")
        pairs = zip(contexts, questions, strict=True)
        return [span for batch in batched(pairs, 8) for span in self._select(batch)]

    def _select(self, batch):
        import torch

        texts = [" ".join(chunks) for chunks, _ in batch]
        questions = [question.strip().rstrip("?") + "?" for _, question in batch]
        encoded = self.tokenizer(
            questions, texts, padding=True, truncation="only_second", max_length=512, stride=96,
            return_offsets_mapping=True, return_overflowing_tokens=True, return_tensors="pt",
        )
        offsets = encoded.pop("offset_mapping").tolist()
        samples = encoded.pop("overflow_to_sample_mapping").tolist()
        best = [None] * len(batch)
        for first in range(0, len(samples), 8):
            inputs = {k: v[first:first + 8].to(self.model.device) for k, v in encoded.items()}
            with torch.inference_mode():
                outputs = self.model(**inputs)
            starts = outputs.start_logits.float().cpu()
            ends = outputs.end_logits.float().cpu()
            for i, (start, end) in enumerate(zip(starts, ends), first):
                sample = samples[i]
                candidate = best_span(start, end, encoded.sequence_ids(i), offsets[i])
                if candidate and (best[sample] is None or candidate[0] > best[sample][0]):
                    best[sample] = candidate
        return [
            fit_span(text, choice[1], choice[2], question, self.decoder_tokenizer, self.budget)
            if choice else ""
            for text, (_, question), choice in zip(texts, batch, best, strict=True)
        ]
