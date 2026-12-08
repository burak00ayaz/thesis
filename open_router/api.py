import os
import requests
from dotenv import load_dotenv

load_dotenv()

MODEL = "openai/gpt-5.6-luna"
TEMPERATURE = 1.0
DECISIONS_MODEL = "openai/gpt-6-luna-decisions"

def send_request(query: str, model: str = MODEL, temperature: float = TEMPERATURE) -> dict:
    api_key = os.environ["OPENROUTER_API_KEY_PERSONAL"]
    response = requests.post(
        url="https://openrouter.ai/api/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        },
        json={
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": query
                }
            ],
            "temperature": temperature,
        }
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


def create_decision(
    state: str | list[dict], questions: dict[str, dict], *, model: str = DECISIONS_MODEL
) -> dict:
    """Evaluate application state with OpenRouter Decisions."""
    api_key = os.environ.get("OPENROUTER_API_KEY_PERSONAL")
    if not api_key:
        raise RuntimeError("Set OPENROUTER_API_KEY to call the OpenRouter Decisions API.")

    response = requests.post(
        url="https://openrouter.ai/api/alpha/decisions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": model, "state": state, "questions": questions},
        timeout=60,
    )
    response.raise_for_status()
    return response.json()
