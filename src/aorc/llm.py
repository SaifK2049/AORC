"""Provider-independent interface and the isolated OpenAI implementation."""

from typing import Protocol, TypeVar

from openai import OpenAI
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class LLMClient(Protocol):
    def generate(self, system: str, user: str, response_type: type[T]) -> T: ...


class OpenAILLM:
    def __init__(self, api_key: str, model: str, timeout: float = 30.0, retries: int = 2):
        self.model = model
        # The SDK retries transient connection errors, timeouts, 408, 409, 429 and 5xx.
        self.client = OpenAI(api_key=api_key, timeout=timeout, max_retries=retries)

    def generate(self, system: str, user: str, response_type: type[T]) -> T:
        result = self.client.chat.completions.parse(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            response_format=response_type,
        )
        message = result.choices[0].message
        if message.refusal:
            raise ValueError("The model refused the request.")
        if message.parsed is None:
            raise ValueError("The model returned no structured response.")
        return response_type.model_validate(message.parsed)
