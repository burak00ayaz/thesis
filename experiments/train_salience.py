"""Train a small passage-only head on MRQA NaturalQuestionsShort train annotations."""
import gzip
import json
import re
from argparse import ArgumentParser
from itertools import batched

import torch
from safetensors.torch import save_file

from lexical_side_channel.salience import Encoder, WEIGHTS, head


def fingerprints(text):
    words = re.findall(r"\w+", text.casefold())
    yield "".join(words)
    for i in range(len(words) - 11):
        yield " ".join(words[i:i + 12])


def examples(path, count, excluded):
    skipped = 0
    with gzip.open(path, "rt", encoding="utf-8") as source:
        header = json.loads(next(source))["header"]
        if header["dataset"] != "NaturalQuestionsShort" or header["split"] != "train":
            raise ValueError("Expected MRQA NaturalQuestionsShort training data")
        for line in source:
            row = json.loads(line)
            if not row["context"].startswith("<P> "):
                continue
            # Restore punctuation spacing while keeping a character-level answer mask.
            positive = {i for qa in row["qas"] for answer in qa["detected_answers"]
                        for a, b in answer["token_spans"] for i in range(a, b + 1)}
            text, mask = "", []
            for i, (word, _) in enumerate(row["context_tokens"]):
                if word.startswith("<") and word.endswith(">"):
                    continue
                if text and not re.match(r"[.,!?;:%')\]]", word) and text[-1] not in "([":
                    text += " "
                    mask.append(False)
                text += word
                mask.extend([i in positive] * len(word))
            if not any(mask) or len(text) > 1600:
                continue
            if not excluded.isdisjoint(fingerprints(text)):
                skipped += 1
                continue
            yield text, mask
            count -= 1
            if count == 0:
                print(f"Excluded {skipped} overlapping training records", flush=True)
                return
    raise ValueError("Too few training paragraphs")


def train(path, count, output):
    from experiments.index_spans import default_corpus

    # Only passage text enters the overlap filter. Do this before fitting any parameters.
    excluded = {key for passage in default_corpus() for key in fingerprints(passage)}
    rows = sorted(examples(path, count, excluded), key=lambda x: len(x[0]))
    torch.manual_seed(42)
    encoder = Encoder()
    device = encoder.model.device
    features, labels = [], []
    for i, batch in enumerate(batched(rows, 16)):
        for idx, spans, hidden in encoder.features([text for text, _ in batch]):
            mask = batch[idx][1]
            features.append(hidden.cpu())
            labels.extend(any(mask[a:b]) for a, b in spans)
        if i % 100 == 0:
            print(i * 16, "/", count, flush=True)
    x = torch.cat(features).to(device)
    y = torch.tensor(labels, device=device, dtype=torch.float32)
    print("Subtokens and positive fraction", len(y), y.mean().item(), flush=True)
    model = head().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(12., device=device))
    for epoch in range(4):
        loss_sum = 0.
        for idx in torch.randperm(len(y), device=device).split(4096):
            optimizer.zero_grad()
            loss = loss_fn(model(x[idx].float()).flatten(), y[idx])
            loss.backward()
            optimizer.step()
            loss_sum += loss.detach() * len(idx)
        print(epoch, loss_sum.item() / len(y), flush=True)
    save_file(model.cpu().state_dict(), str(output), metadata={"paragraphs": str(count)})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("path")
    cli.add_argument("--count", type=int, default=16000)
    cli.add_argument("--output", default=WEIGHTS)
    args = cli.parse_args()
    train(args.path, args.count, args.output)
