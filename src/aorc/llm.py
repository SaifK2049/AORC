"""Provider-independent interface and the isolated OpenAI implementation."""

from threading import Lock
from typing import Protocol, TypeVar

from openai import OpenAI
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class InvalidModelResponse(ValueError):
    """The provider returned no usable structured response."""


class LLMClient(Protocol):
    def generate(self, system: str, user: str, response_type: type[T]) -> T: ...


class OpenAILLM:
    def __init__(
        self, api_key: str, model: str, timeout: float = 30.0, retries: int = 2
    ):
        self.model = model
        self._usage_lock = Lock()
        self._responses = 0
        self._missing_usage = 0
        self._input_tokens = 0
        self._output_tokens = 0
        # The SDK retries transient connection errors, timeouts, 408, 409, 429 and 5xx.
        self.client = OpenAI(api_key=api_key, timeout=timeout, max_retries=retries)

    def generate(self, system: str, user: str, response_type: type[T]) -> T:
        result = self.client.chat.completions.parse(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            response_format=response_type,
        )
        with self._usage_lock:
            self._responses += 1
            if result.usage is None:
                self._missing_usage += 1
            else:
                self._input_tokens += result.usage.prompt_tokens
                self._output_tokens += result.usage.completion_tokens
        message = result.choices[0].message
        if message.refusal:
            raise InvalidModelResponse("The model refused the request.")
        if message.parsed is None:
            raise InvalidModelResponse("The model returned no structured response.")
        return response_type.model_validate(message.parsed)

    def usage_summary(self) -> str:
        with self._usage_lock:
            details = (
                f"Model: {self.model}; recorded usage: {self._input_tokens} input tokens, "
                f"{self._output_tokens} output tokens across {self._responses} responses."
            )
            if self._missing_usage:
                details += (
                    f" Usage was unavailable for {self._missing_usage} responses."
                )
            return details + " Failed requests and retries may not be included."
