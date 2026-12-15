"""Offline-only encoder and token salience head. Inputs are raw passages."""
from pathlib import Path

import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

ENCODER = "deepset/deberta-v3-base-squad2"
REVISION = "eea39c60cc305c2e4a9504f5ff117294bebb42db"
WEIGHTS = Path(__file__).with_name("salience.safetensors")


def head():
    return nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 128), nn.GELU(),
                         nn.Dropout(0.2), nn.Linear(128, 1))


class Encoder:
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(ENCODER, revision=REVISION)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        self.model = AutoModel.from_pretrained(ENCODER, revision=REVISION, dtype=dtype).to(device).eval()

    @torch.no_grad()
    def features(self, texts):
        batch = self.tokenizer(texts, padding=True, truncation=True, max_length=512, stride=64,
                               return_offsets_mapping=True, return_overflowing_tokens=True,
                               return_tensors="pt")
        offsets = batch.pop("offset_mapping").tolist()
        samples = batch.pop("overflow_to_sample_mapping").tolist()
        for start in range(0, len(samples), 16):
            inputs = {k: v[start:start + 16].to(self.model.device) for k, v in batch.items()}
            hidden = self.model(**inputs, output_hidden_states=True).hidden_states[-4]
            for i, features in enumerate(hidden, start):
                # DeBERTa's fast tokenizer includes leading whitespace in some offsets.
                text = texts[samples[i]]
                spans, indices = [], []
                for j, (a, b) in enumerate(offsets[i]):
                    while a < b and text[a].isspace():
                        a += 1
                    if a < b:
                        spans.append((a, b))
                        indices.append(j)
                yield samples[i], spans, features[indices]


class Scorer:
    def __init__(self, weights=WEIGHTS):
        from safetensors.torch import load_file

        self.encoder = Encoder()
        self.head = head()
        self.head.load_state_dict(load_file(str(weights)))
        self.head.to(self.encoder.model.device).eval()

    @torch.inference_mode()
    def score(self, passages):
        results = [[] for _ in passages]
        for i, spans, hidden in self.encoder.features(passages):
            scores = self.head(hidden.float()).flatten().sigmoid().tolist()
            results[i].extend(zip(spans, scores, strict=True))
        return results
