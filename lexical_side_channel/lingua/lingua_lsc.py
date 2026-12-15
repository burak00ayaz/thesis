from lexical_side_channel.lsc import LexicalSideChannelMethod


rates = [0.8, 0.5, 0.33, 0.25, 0.2, 0.1]

DEFAULT_RETENTION_RATE = 0.25


class LinguaLSC(LexicalSideChannelMethod):
    def __init__(self, rate: float = DEFAULT_RETENTION_RATE):
        if not 0 < rate <= 1:
            raise ValueError("Lingua retention rate must be greater than 0 and at most 1")

        import torch
        from llmlingua import PromptCompressor

        self.rate = rate
        self.compressor = PromptCompressor(
            model_name="microsoft/llmlingua-2-xlm-roberta-large-meetingbank",
            use_llmlingua2=True,
            device_map="cuda" if torch.cuda.is_available() else "cpu",
        )

    def process(self, context: list[str], question: str = "") -> str:
        context_text = "\n".join(context).strip()
        if not context_text:
            return ""

        result = self.compressor.compress_prompt(
            context_text,
            rate=self.rate,
            force_tokens=["\n", "?"],
        )
        return result["compressed_prompt"]
