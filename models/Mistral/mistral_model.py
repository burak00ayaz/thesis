import logging
from collections.abc import Iterable, Iterator

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from corpus.types import Triplet
from models.model import ModelAbstract


class MistralModel(ModelAbstract):
    DTYPE = torch.float16
    MAX_NEW_TOKENS = 64
    BATCH_SIZE = 8
    LONG_CONTEXT_BATCH_SIZE = 4
    LONG_CONTEXT_PASSAGES = 10
    LONG_CONTEXT_PROMPT_TOKENS = 1_000

    def __init__(self):
        super().__init__(
            backbone_model="Mistral-7B-Instruct-v0.2",
            soft_compression=None,
            compression_ratio=None
        )
        self.tokenizer = AutoTokenizer.from_pretrained("mistralai/Mistral-7B-Instruct-v0.2")
        self.tokenizer.padding_side = "left"
        self.tokenizer.pad_token = self.tokenizer.unk_token
        self.model = AutoModelForCausalLM.from_pretrained(
            "mistralai/Mistral-7B-Instruct-v0.2",
            dtype=self.DTYPE,
            attn_implementation="sdpa",
        ).to("cuda")
        self.model.eval()

    @staticmethod
    def _prompt(question: str, context: list[str]) -> str:
        if not context:
            return f"Answer the question as briefly as possible.\n\nQuestion:\n{question}\n\nAnswer:"
        passages = "\n\n".join(context)
        return f"""
Extract relevant information from provided documents and answer the question as briefly as possible.

Context:
{passages}

Question:
{question}

Answer:
""".strip()

    def _tokenize(self, inputs: Iterable[tuple[str, list[str]]]) -> list[list[int]]:
        return self.tokenizer.apply_chat_template(
            [
                [{"role": "user", "content": self._prompt(question, context)}]
                for question, context in inputs
            ],
            add_generation_prompt=True,
            tokenize=True,
            return_dict=False,
        )

    def _generate(self, input_ids: list[list[int]], max_new_tokens: int) -> list[str]:
        inputs = self.tokenizer.pad(
            {"input_ids": input_ids},
            padding=True,
            return_attention_mask=True,
            return_tensors="pt",
        ).to(self.model.device)
        input_len = inputs["input_ids"].shape[-1]

        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        answers = self.tokenizer.batch_decode(outputs[:, input_len:].cpu(), skip_special_tokens=True)
        return [answer.strip() for answer in answers]

    def answer_question(
        self, question: str, context: list[str], max_new_tokens: int = MAX_NEW_TOKENS,
    ) -> str:
        return self._generate(self._tokenize([(question, context)]), max_new_tokens)[0]

    def iter_batch_answers(
        self, triplets: list[Triplet], max_new_tokens: int = MAX_NEW_TOKENS,
    ) -> Iterator[tuple[int, str]]:
        """Yield each answer with its input index as generation completes."""
        if not triplets:
            return

        input_ids = self._tokenize((triplet.question, triplet.context) for triplet in triplets)
        ordered_indices = sorted(range(len(triplets)), key=lambda index: len(input_ids[index]))
        start = 0
        while start < len(ordered_indices):
            batch_indices = ordered_indices[start:start + self.BATCH_SIZE]
            # The benchmark stores full text in one field, so its passage count can be lost.
            if any(
                len(triplets[index].context) >= self.LONG_CONTEXT_PASSAGES
                or len(input_ids[index]) >= self.LONG_CONTEXT_PROMPT_TOKENS
                for index in batch_indices
            ):
                batch_indices = batch_indices[:self.LONG_CONTEXT_BATCH_SIZE]
            start += len(batch_indices)

            try:
                answers = self._generate([input_ids[index] for index in batch_indices], max_new_tokens)
            except torch.OutOfMemoryError:
                if len(batch_indices) == 1:
                    raise
            else:
                yield from zip(batch_indices, answers, strict=True)
                continue

            # The failed generation's traceback can hold CUDA tensors until the handler exits.
            torch.cuda.empty_cache()
            logging.getLogger(__name__).warning(
                "Mistral ran out of CUDA memory for %d prompts. Retrying individually.",
                len(batch_indices),
            )
            for index in batch_indices:
                yield index, self._generate([input_ids[index]], max_new_tokens)[0]

    def answer_questions_batch(
        self, triplets: list[Triplet], max_new_tokens: int = MAX_NEW_TOKENS,
    ) -> list[str]:
        answers = [""] * len(triplets)
        for index, answer in self.iter_batch_answers(triplets, max_new_tokens):
            answers[index] = answer
        return answers


if __name__ == "__main__":
    model = MistralModel()
    question = "What is the capital of France?"
    context = ["France is a country in Europe. Its capital city is Paris."]
    answer = model.answer_question(question, context)
    print("Answer:", answer)
