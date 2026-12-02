import unittest
from unittest.mock import patch

import httpx
from openai import APITimeoutError, OpenAI

from aorc.llm import OpenAILLM
from aorc.models import Plan


class LLMTests(unittest.TestCase):
    def test_timeouts_are_retried_with_a_fixed_limit(self):
        attempts = []
        def timeout(request):
            attempts.append(request)
            raise httpx.ReadTimeout("timed out", request=request)
        llm = OpenAILLM("test-key", "test-model", timeout=0.1, retries=2)
        llm.client = OpenAI(api_key="test-key", timeout=0.1, max_retries=2,
                            http_client=httpx.Client(transport=httpx.MockTransport(timeout)))
        with patch("time.sleep"):
            with self.assertRaises(APITimeoutError):
                llm.generate("system", "user", Plan)
        self.assertEqual(len(attempts), 3)

    def test_invalid_structured_response_is_rejected(self):
        response = {"id": "test", "object": "chat.completion", "created": 0, "model": "test-model",
                    "choices": [{"index": 0, "finish_reason": "stop", "message": {
                        "role": "assistant", "content": '{"technical_task":" ","security_task":"x"}'}}]}
        llm = OpenAILLM("test-key", "test-model")
        llm.client = OpenAI(api_key="test-key", max_retries=0, http_client=httpx.Client(
            transport=httpx.MockTransport(lambda request: httpx.Response(200, json=response))))
        with self.assertRaises(ValueError):
            llm.generate("system", "user", Plan)
