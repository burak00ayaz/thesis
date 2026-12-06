import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from models.model import ModelAbstract

class MistralModel(ModelAbstract):
    def __init__(self):
        super().__init__(
            backbone_model="Mistral-7B-Instruct-v0.2",
            soft_compression=None,
            compression_ratio=None
        )
        self.tokenizer = AutoTokenizer.from_pretrained("mistralai/Mistral-7B-Instruct-v0.2")
        self.model = AutoModelForCausalLM.from_pretrained(
            "mistralai/Mistral-7B-Instruct-v0.2",
            dtype=torch.bfloat16,
        ).to("cuda")
        self.model.eval()

    def answer_question(self, question: str, context: list[str], max_new_tokens: int = 128) -> str:
        if context:
            assert len(context) == 1
            prompt = f"""
Extract relevant information from provided documents and answer the question as briefly as possible.

Context:
{context[0]}

Question:
{question}

Answer:
""".strip()
        else:
            prompt = f"Answer the question as briefly as possible.\n\nQuestion:\n{question}\n\nAnswer:"
        messages = [
            {"role": "user", "content": prompt}
        ]

        inputs = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt",
            return_dict=True,
        ).to(self.model.device)

        input_len = inputs["input_ids"].shape[-1]

        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        generated_tokens = outputs[0][input_len:]
        answer = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
        return answer.strip()

    def answer_questions_batch(self, triplets: list) -> list[str]:
        # throw an error if this method is not implemented for MistralModel
        raise NotImplementedError("This method is not implemented for MistralModel")


if __name__ == "__main__":
    model = MistralModel()
    question = "What is the capital of France?"
    context = ["France is a country in Europe. Its capital city is Paris."]
    answer = model.answer_question(question, context)
    print("Answer:", answer)