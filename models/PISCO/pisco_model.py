import logging
import shutil
from collections import defaultdict
from collections.abc import Iterable, Iterator, Sequence
from itertools import batched
from pathlib import Path

import torch
from transformers import AutoModel

from corpus.types import Triplet
from models.model import ModelAbstract


logger = logging.getLogger(__name__)


class PiscoModel(ModelAbstract):
    DTYPE = torch.float16
    ATTN_IMPLEMENTATION = "sdpa"
    MAX_NEW_TOKENS = 64
    COMPRESSION_BATCH_SIZE = 8
    # Each entry gives the maximum passage count and the corresponding batch size.
    ANSWER_BATCH_SIZES = ((4, 64), (10, 32), (None, 16))

    def __init__(self):
        super().__init__(
            backbone_model="Mistral-7B-Instruct-v0.2",
            soft_compression="PISCO",
            compression_ratio=16
        )
        self.model = AutoModel.from_pretrained(
            'naver/pisco-mistral',
            trust_remote_code=True,
            attn_implementation=self.ATTN_IMPLEMENTATION,
        ).to(self.DTYPE).to("cuda").eval()

        self.compression_dir = Path("models/PISCO/temp")

    def _embedding_path(self, triplet: Triplet) -> Path:
        """
        Gives every (dataset, question_id) pair its own compressed-context file.
        """
        dataset_name = (
            triplet.dataset.value
            if hasattr(triplet.dataset, "value")
            else str(triplet.dataset)
        )

        dataset_dir = self.compression_dir / dataset_name
        dataset_dir.mkdir(parents=True, exist_ok=True)

        return dataset_dir / f"{triplet.question_id}.pt"

    def _remove_temp_files(self):
        if self.compression_dir.exists():
            shutil.rmtree(self.compression_dir)

    def _compress_documents(self, passages: tuple[str, ...]) -> torch.Tensor:
        with torch.inference_mode():
            return self.model.compress_documents(list(passages)).cpu()

    def _compress_passages(self, passages: Iterable[str]) -> dict[str, torch.Tensor]:
        embeddings = {}
        for batch in batched(dict.fromkeys(passages), self.COMPRESSION_BATCH_SIZE):
            try:
                compressed = self._compress_documents(batch)
            except torch.OutOfMemoryError:
                if len(batch) == 1:
                    raise
            else:
                embeddings.update(zip(batch, compressed, strict=True))
                continue

            torch.cuda.empty_cache()
            logger.warning(
                "PISCO ran out of CUDA memory compressing %d passages. Retrying individually.",
                len(batch),
            )
            for passage in batch:
                (embeddings[passage],) = self._compress_documents((passage,))
        return embeddings

    def _compress_contexts(self, triplets: list[Triplet]) -> list[list[torch.Tensor]]:
        for triplet in triplets:
            if not triplet.context:
                raise ValueError(f"Triplet {triplet.question_id} has an empty context.")

        embeddings = self._compress_passages(passage for triplet in triplets for passage in triplet.context)
        return [[embeddings[passage] for passage in triplet.context] for triplet in triplets]

    def _generate(
        self, batch: list[tuple[str, Sequence[torch.Tensor]]], max_new_tokens: int,
    ) -> list[str]:
        with torch.inference_mode():
            # PISCO expects passages flattened in question order, with a fixed count per question.
            compressed = torch.stack([embedding for _, context in batch for embedding in context])
            return self.model.generate_from_compressed_documents_and_questions(
                questions=[question for question, _ in batch],
                compressed_documents=compressed.to(device=self.model.decoder.device, dtype=self.DTYPE),
                max_new_tokens=max_new_tokens,
            )

    def _iter_compressed_answers(
        self,
        triplets: list[Triplet],
        contexts: Sequence[Sequence[torch.Tensor]],
        max_new_tokens: int,
    ) -> Iterator[tuple[int, str]]:
        groups = defaultdict(list)
        for index, context in enumerate(contexts):
            groups[len(context)].append(index)

        for passage_count, indices in sorted(groups.items()):
            batch_size = next(
                size for limit, size in self.ANSWER_BATCH_SIZES
                if limit is None or passage_count <= limit
            )
            start = 0
            while start < len(indices):
                batch_indices = indices[start:start + batch_size]
                batch = [(triplets[index].question, contexts[index]) for index in batch_indices]
                try:
                    answers = self._generate(batch, max_new_tokens)
                except torch.OutOfMemoryError:
                    if len(batch) == 1:
                        raise
                else:
                    yield from zip(batch_indices, answers, strict=True)
                    start += len(batch_indices)
                    continue

                # Let the failed call's traceback release its CUDA tensors before clearing the cache.
                torch.cuda.empty_cache()
                batch_size = (len(batch_indices) + 1) // 2
                logger.warning(
                    "PISCO ran out of CUDA memory answering %d questions. "
                    "Retrying with up to %d questions per batch.",
                    len(batch_indices), batch_size,
                )

    def iter_batch_answers(
        self, triplets: list[Triplet], max_new_tokens: int = MAX_NEW_TOKENS,
    ) -> Iterator[tuple[int, str]]:
        """Compress each distinct passage once and yield answers with their input indices."""
        yield from self._iter_compressed_answers(triplets, self._compress_contexts(triplets), max_new_tokens)

    def batch_compress_and_save(self, triplets: list[Triplet]):
        contexts = self._compress_contexts(triplets)
        for triplet, context in zip(triplets, contexts, strict=True):
            torch.save(
                {
                    "retrieval_embeds": torch.stack(context),
                    "num_chunks": len(context),
                },
                self._embedding_path(triplet),
            )

    def batch_load_and_answer(
        self, triplets: list[Triplet], max_new_tokens: int = MAX_NEW_TOKENS,
    ) -> list[str]:
        """Load saved embeddings and return answers in input order."""
        contexts = []
        for triplet in triplets:
            if not triplet.context:
                raise ValueError(f"Triplet {triplet.question_id} has an empty context.")
            embedding_path = self._embedding_path(triplet)
            if not embedding_path.exists():
                raise FileNotFoundError(
                    f"No compressed context found for {triplet.question_id}: {embedding_path}"
                )

            saved = torch.load(embedding_path, map_location="cpu", weights_only=True)
            retrieval_embeds = saved["retrieval_embeds"]
            num_chunks = saved["num_chunks"]
            if num_chunks != len(triplet.context):
                raise RuntimeError(
                    f"Saved PISCO embedding count does not match current context for {triplet.question_id}. "
                    f"Saved: {num_chunks}, current: {len(triplet.context)}."
                )
            if retrieval_embeds.shape[0] != num_chunks:
                raise RuntimeError(
                    f"Corrupted PISCO embedding file for {triplet.question_id}: "
                    f"{retrieval_embeds.shape[0]} embeddings but metadata says {num_chunks} chunks."
                )
            contexts.append(retrieval_embeds.unbind())
        answers = sorted(self._iter_compressed_answers(triplets, contexts, max_new_tokens))
        self._remove_temp_files()
        return [answer for _, answer in answers]

    def answer_questions_batch(
        self, triplets: list[Triplet], max_new_tokens: int = MAX_NEW_TOKENS,
    ) -> list[str]:
        return [answer for _, answer in sorted(self.iter_batch_answers(triplets, max_new_tokens))]

    def answer_question(
        self, question: str, context: list[str], max_new_tokens: int = MAX_NEW_TOKENS,
    ) -> str:
        if not context:
            raise ValueError("PISCO needs at least one passage.")
        embeddings = self._compress_passages(context)
        return self._generate([(question, [embeddings[passage] for passage in context])], max_new_tokens)[0]


if __name__ == "__main__":
    model = PiscoModel()
    question = "What is the capital of France?"
    context = ["France is a country in Europe. Its capital city is Paris."]
    answer = model.answer_question(question, context)
    print("Answer:", answer)
