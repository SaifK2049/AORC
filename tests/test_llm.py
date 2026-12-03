import unittest
from unittest.mock import patch

import httpx
from openai import APITimeoutError, AuthenticationError, NotFoundError, OpenAI
from pydantic import ValidationError

from aorc.cli import error_message
from aorc.llm import OpenAILLM
from aorc.models import Plan


class LLMTests(unittest.TestCase):
    def test_usage_records_provider_counts_and_missing_usage(self):
        response = {
            "id": "test",
            "object": "chat.completion",
            "created": 0,
            "model": "test-model",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": '{"technical_task":"t","security_task":"s"}',
                    },
                }
            ],
            "usage": {"prompt_tokens": 30, "completion_tokens": 12, "total_tokens": 42},
        }
        llm = OpenAILLM("test-key", "test-model")
        llm.client = OpenAI(
            api_key="test-key",
            max_retries=0,
            http_client=httpx.Client(
                transport=httpx.MockTransport(
                    lambda request: httpx.Response(200, json=response)
                )
            ),
        )
        llm.generate("system", "user", Plan)
        del response["usage"]
        llm.generate("system", "user", Plan)
        summary = llm.usage_summary()
        self.assertIn("test-model", summary)
        self.assertIn("30 input tokens, 12 output tokens across 2 responses", summary)
        self.assertIn("unavailable for 1 responses", summary)
        self.assertIn("Failed requests and retries may not be included", summary)

    def test_errors_are_specific_without_provider_details(self):
        request = httpx.Request("POST", "https://example.test")
        cases = [
            (APITimeoutError(request=request), "timed out"),
            (
                AuthenticationError(
                    "secret detail",
                    response=httpx.Response(401, request=request),
                    body=None,
                ),
                "API key was rejected",
            ),
            (
                NotFoundError(
                    "secret detail",
                    response=httpx.Response(404, request=request),
                    body=None,
                ),
                "not found",
            ),
        ]
        for error, expected in cases:
            with self.subTest(error=type(error).__name__):
                result = error_message(error)
                self.assertIn(expected, result)
                self.assertNotIn("secret detail", result)
        with self.assertRaises(ValidationError) as caught:
            Plan(technical_task="", security_task="s")
        self.assertIn("invalid structured response", error_message(caught.exception))

    def test_timeouts_are_retried_with_a_fixed_limit(self):
        attempts = []

        def timeout(request):
            attempts.append(request)
            raise httpx.ReadTimeout("timed out", request=request)

        llm = OpenAILLM("test-key", "test-model", timeout=0.1, retries=2)
        llm.client = OpenAI(
            api_key="test-key",
            timeout=0.1,
            max_retries=2,
            http_client=httpx.Client(transport=httpx.MockTransport(timeout)),
        )
        with patch("time.sleep"):
            with self.assertRaises(APITimeoutError):
                llm.generate("system", "user", Plan)
        self.assertEqual(len(attempts), 3)

    def test_invalid_structured_response_is_rejected(self):
        response = {
            "id": "test",
            "object": "chat.completion",
            "created": 0,
            "model": "test-model",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": '{"technical_task":" ","security_task":"x"}',
                    },
                }
            ],
        }
        llm = OpenAILLM("test-key", "test-model")
        llm.client = OpenAI(
            api_key="test-key",
            max_retries=0,
            http_client=httpx.Client(
                transport=httpx.MockTransport(
                    lambda request: httpx.Response(200, json=response)
                )
            ),
        )
        with self.assertRaises(ValueError):
            llm.generate("system", "user", Plan)
