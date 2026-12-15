"""Measure changes in the question block using the answering model's tokenizer."""
from models.model import Model


def decoder_tokenizer(model):
    from transformers import AutoTokenizer

    if model == Model.XRAG:
        return AutoTokenizer.from_pretrained("Hannibal046/xrag-7b", use_fast=False)
    return AutoTokenizer.from_pretrained("mistralai/Mistral-7B-Instruct-v0.2")


def extra_tokens(tokenizer, model, question, augmented):
    prefix = {Model.PISCO: "Question:", Model.XRAG: "Question: ", Model.MISTRAL: "Question:\n"}[model]
    return len(tokenizer.encode(prefix + augmented)) - len(tokenizer.encode(prefix + question))
