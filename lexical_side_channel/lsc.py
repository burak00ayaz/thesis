from abc import ABC, abstractmethod
from enum import Enum


class LexicalSideChannelBaseline(Enum):
    SPACY_LSC = "spacy_lsc"
    GLINER_LSC = "gliner_lsc"
    LINGUA_LSC = "lingua_lsc"
    SPAN_LSC = "span_lsc"
    SPAN_OFFLINE = "span_offline"


class LexicalSideChannelMethod(ABC):
    def process_batch(self, contexts: list[list[str]], questions: list[str]) -> list[str]:
        return [self.process(context, question) for context, question in zip(contexts, questions, strict=True)]

    @abstractmethod
    def process(self, context: list[str], question: str = "") -> str:
        pass


def get_lexical_side_channel_method(
    baseline: LexicalSideChannelBaseline,
    *,
    rate: float | None = None,
    budget: int | None = None,
) -> LexicalSideChannelMethod:
    if baseline == LexicalSideChannelBaseline.SPAN_OFFLINE:
        raise ValueError("span_offline requires raw passages and a prebuilt index. Use span_offline.lookup().")
    if budget is not None and baseline != LexicalSideChannelBaseline.SPAN_LSC:
        raise ValueError("A token budget is only supported by the span side channel")
    if rate is not None and baseline != LexicalSideChannelBaseline.LINGUA_LSC:
        raise ValueError("A retention rate is only supported by the Lingua side channel")

    if baseline == LexicalSideChannelBaseline.SPAN_LSC:
        from lexical_side_channel.span_lsc import SpanLSC
        return SpanLSC() if budget is None else SpanLSC(budget)
    if baseline == LexicalSideChannelBaseline.SPACY_LSC:
        from lexical_side_channel.spacy.spacy_lsc import SpacyLSC
        return SpacyLSC()
    elif baseline == LexicalSideChannelBaseline.GLINER_LSC:
        from lexical_side_channel.gliner.gliner_lsc import GlinerLSC
        return GlinerLSC()
    elif baseline == LexicalSideChannelBaseline.LINGUA_LSC:
        from lexical_side_channel.lingua.lingua_lsc import LinguaLSC
        return LinguaLSC() if rate is None else LinguaLSC(rate=rate)
    else:
        raise ValueError(f"Unsupported lexical side channel baseline: {baseline}")
