import gc
import logging
import shutil
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

import torch
from transformers import AutoTokenizer

from corpus.types import Triplet
from models.model import ModelAbstract
from models.xRAG.src.language_modeling.utils import XRAG_TOKEN, get_retrieval_embeds
from models.xRAG.src.model import SFR, XMistralForCausalLM


logger = logging.getLogger(__name__)


def _run_batches[T, R](
    items: list[T],
    batch_size: int,
    process_batch: Callable[[list[T]], Iterable[R]],
    stage: str,
) -> Iterator[tuple[T, R]]:
    start = 0
    while start < len(items):
        batch = items[start:start + batch_size]
        try:
            results = process_batch(batch)
        except torch.OutOfMemoryError:
            if len(batch) == 1:
                raise
        else:
            yield from zip(batch, results, strict=True)
            start += len(batch)
            continue

        # Clear the cache after the failed call's traceback has released its tensors.
        torch.cuda.empty_cache()
        batch_size = (len(batch) + 1) // 2
        logger.warning(
            "xRAG ran out of CUDA memory during %s with %d items. Retrying with a batch size of %d.",
            stage,
            len(batch),
            batch_size,
        )


class xRAGModel(ModelAbstract):
    DTYPE = torch.float16
    ATTN_IMPLEMENTATION = "sdpa"
    MAX_NEW_TOKENS = 64
    COMPRESSION_MAX_LENGTH = 180
    COMPRESSION_BATCH_SIZE = 16
    BATCH_SIZE = 32

    def __init__(self):
        super().__init__(
            backbone_model="Mistral-7B-Instruct-v0.2",
            soft_compression="xrag-7b",
            compression_ratio=128,
        )
        self.device = "cuda"
        self.dtype = self.DTYPE
        self.xrag_name = "Hannibal046/xrag-7b"
        self.retriever_name = "Salesforce/SFR-Embedding-Mistral"
        self.compression_dir = Path("models/xRAG/temp")

    @staticmethod
    def _release_cuda_cache():
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _embedding_path(self, triplet: Triplet) -> Path:
        dataset_name = (
            triplet.dataset.value
            if hasattr(triplet.dataset, "value")
            else str(triplet.dataset)
        )
        dataset_dir = self.compression_dir / dataset_name
        dataset_dir.mkdir(parents=True, exist_ok=True)
        return dataset_dir / f"{triplet.question_id}.pt"

    def _compress_passages(self, passages: list[str]) -> dict[str, torch.Tensor]:
        tokenizer = AutoTokenizer.from_pretrained(self.retriever_name)
        retriever = SFR.from_pretrained(
            self.retriever_name,
            dtype=self.dtype,
            attn_implementation=self.ATTN_IMPLEMENTATION,
        ).to(self.device).eval()
        retriever.config.use_cache = False

        def compress(batch: list[str]) -> torch.Tensor:
            inputs = tokenizer(
                batch,
                max_length=self.COMPRESSION_MAX_LENGTH,
                truncation=True,
                padding=True,
                return_tensors="pt",
            ).to(self.device)
            with torch.inference_mode():
                return get_retrieval_embeds(retriever, inputs["input_ids"], inputs["attention_mask"]).cpu()

        return dict(_run_batches(passages, self.COMPRESSION_BATCH_SIZE, compress, "passage compression"))

    def _compress_contexts(self, triplets: list[Triplet]) -> list[list[torch.Tensor]]:
        if not triplets:
            return []
        for triplet in triplets:
            if not triplet.context:
                raise ValueError(f"Triplet {triplet.question_id} has an empty context.")

        passages = list(dict.fromkeys(passage for triplet in triplets for passage in triplet.context))
        embeddings = self._compress_passages(passages)
        # Only the CPU embeddings survive this stage, leaving room for the decoder.
        self._release_cuda_cache()
        return [[embeddings[passage] for passage in triplet.context] for triplet in triplets]

    @staticmethod
    def _prompt(triplet: Triplet) -> str:
        compressed_context = "\n".join(
            f"Context {i}: {XRAG_TOKEN}" for i in range(1, len(triplet.context) + 1)
        )
        return (
            "[INST] Extract relevant information from provided documents and answer the question as briefly as possible.\n\n"
            f"{compressed_context}\n\n"
            f"Question: {triplet.question}\n"
            " [/INST] Answer:"
        )

    def _iter_compressed_answers(
        self,
        triplets: list[Triplet],
        contexts: list[list[torch.Tensor]],
        max_new_tokens: int,
    ) -> Iterator[tuple[int, str]]:
        if not triplets:
            return
        tokenizer = AutoTokenizer.from_pretrained(
            self.xrag_name,
            padding_side="left",
            add_eos_token=False,
            use_fast=False,
        )
        xrag_token_id = tokenizer.convert_tokens_to_ids(XRAG_TOKEN)
        token_ids = tokenizer([self._prompt(triplet) for triplet in triplets])["input_ids"]
        for triplet, ids, context in zip(triplets, token_ids, contexts, strict=True):
            num_xrag_tokens = ids.count(xrag_token_id)
            if num_xrag_tokens != len(context):
                raise RuntimeError(
                    f"xRAG token/embedding mismatch for {triplet.question_id}: "
                    f"{num_xrag_tokens} xRAG tokens but {len(context)} embeddings."
                )
        ordered_indices = sorted(range(len(triplets)), key=lambda index: len(token_ids[index]))

        decoder = XMistralForCausalLM.from_pretrained(
            self.xrag_name,
            dtype=self.dtype,
            attn_implementation=self.ATTN_IMPLEMENTATION,
        ).to(self.device).eval()
        decoder.set_xrag_token_id(xrag_token_id)

        def answer(indices: list[int]) -> list[str]:
            inputs = tokenizer.pad(
                {"input_ids": [token_ids[index] for index in indices]},
                padding=True,
                return_attention_mask=True,
                return_tensors="pt",
            ).to(self.device)
            with torch.inference_mode():
                # The decoder replaces placeholders in row order.
                retrieval_embeds = torch.stack(
                    [embedding for index in indices for embedding in contexts[index]]
                ).to(device=self.device, dtype=self.dtype)
                outputs = decoder.generate(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    retrieval_embeds=retrieval_embeds,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )

            # Generation from inputs_embeds returns only new tokens.
            answers = tokenizer.batch_decode(
                outputs.cpu(), skip_special_tokens=True, clean_up_tokenization_spaces=False,
            )
            return [answer.strip() for answer in answers]

        try:
            yield from _run_batches(ordered_indices, self.BATCH_SIZE, answer, "answer generation")
        finally:
            del decoder
            self._release_cuda_cache()

    def iter_batch_answers(
        self, triplets: list[Triplet], max_new_tokens: int = MAX_NEW_TOKENS,
    ) -> Iterator[tuple[int, str]]:
        """Yield answers with their input indices after compressing their contexts."""
        contexts = self._compress_contexts(triplets)
        yield from self._iter_compressed_answers(triplets, contexts, max_new_tokens)

    def batch_compress_and_save(self, triplets: list[Triplet]):
        contexts = self._compress_contexts(triplets)
        for triplet, context in zip(triplets, contexts, strict=True):
            torch.save(
                {"retrieval_embeds": torch.stack(context), "num_chunks": len(context)},
                self._embedding_path(triplet),
            )

    def batch_load_and_answer(
        self, triplets: list[Triplet], max_new_tokens: int = MAX_NEW_TOKENS,
    ) -> list[str]:
        contexts = []
        for triplet in triplets:
            if not triplet.context:
                raise ValueError(f"Triplet {triplet.question_id} has an empty context.")
            path = self._embedding_path(triplet)
            if not path.exists():
                raise FileNotFoundError(f"No compressed context found for {triplet.question_id}: {path}")
            saved = torch.load(path, map_location="cpu", weights_only=True)
            retrieval_embeds = saved["retrieval_embeds"]
            num_chunks = saved["num_chunks"]
            if num_chunks != len(triplet.context):
                raise RuntimeError(
                    f"Saved xRAG embedding count does not match the context for {triplet.question_id}. "
                    f"Saved: {num_chunks}, current: {len(triplet.context)}."
                )
            if retrieval_embeds.shape[0] != num_chunks:
                raise RuntimeError(
                    f"Corrupted xRAG embedding file for {triplet.question_id}: "
                    f"{retrieval_embeds.shape[0]} embeddings but metadata says {num_chunks} chunks."
                )
            contexts.append(list(retrieval_embeds.unbind()))
        answers = sorted(self._iter_compressed_answers(triplets, contexts, max_new_tokens))
        if self.compression_dir.exists():
            shutil.rmtree(self.compression_dir)
        return [answer for _, answer in answers]

    def answer_questions_batch(
        self, triplets: list[Triplet], max_new_tokens: int = MAX_NEW_TOKENS,
    ) -> list[str]:
        return [answer for _, answer in sorted(self.iter_batch_answers(triplets, max_new_tokens))]

    def answer_question(self, triplet: Triplet, max_new_tokens: int = MAX_NEW_TOKENS) -> str:
        return self.answer_questions_batch([triplet], max_new_tokens)[0]
